#!/usr/bin/env python
# coding: utf-8

# # 6. Annotation
#
# ## Purpose
# Annotate the single-cell and organoid profiles of one z-step dataset with treatment, drug and
# microscope metadata, and give the columns standard `Metadata_*` names.
#
# Copied from `4.processing_image_based_profiles`, with these changes:
# - There are no deep-learning profiles.
# - A z-step dataset (e.g. `NF0037_T1-Z-0.5`) uses the platemap, tumor type and viabilities of its
#   parent patient (`NF0037_T1`).
# - `Metadata_Microscopy_ZResolutionUm` is the dataset's z-step size, not always 1 um.
#
# ## Inputs
# - `2.combined_profiles/sc.parquet` and `2.combined_profiles/organoid.parquet` from step 5
# - `config/platemaps/`, `config/drug_information/`, `config/patient_tumor_information/`, `config/viabilities/`
#
# ## Outputs
# `3.annotated_profiles/sc_anno.parquet` and `3.annotated_profiles/organoid_anno.parquet`
#
# ## Notes
# Location and neighbor features become `Metadata_*`, so normalization and feature selection do not use them.

# In[ ]:


import os
import pathlib
import re

import pandas as pd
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


# ## Combine the metadata into a single annotation file

# In[ ]:


# a z-step dataset is the same plate as its parent patient
parent_patient = re.sub(r"-Z-[0-9.]+$", "", patient)

barcode_platemap = pd.read_csv(
    pathlib.Path(f"{root_dir}/config/platemaps/barcode_platemap.csv").resolve(
        strict=True
    )
)
platemap_matches = barcode_platemap.loc[
    barcode_platemap["patient_tumor_barcode"] == parent_patient, "platemap_number"
]
if len(platemap_matches) != 1:
    raise ValueError(
        f"Expected exactly one platemap_number for patient {patient} "
        f"(looked up as {parent_patient}) in "
        f"config/platemaps/barcode_platemap.csv, found {len(platemap_matches)}"
    )
platemap = platemap_matches.iloc[0]

# plate layout: well -> treatment, dose, target, class and therapeutic category
drug_information = pd.read_csv(
    pathlib.Path(f"{root_dir}/config/drug_information/drug_information.csv")
)
platemap_df = pd.read_csv(pathlib.Path(f"{root_dir}/config/platemaps/{platemap}.csv"))
# if % is in Treatment then delete the space leading to %
platemap_df["Treatment"] = platemap_df["Treatment"].str.replace(
    r"\s+%", "%", regex=True
)
annotation_df = (
    pd.merge(platemap_df, drug_information, on="Treatment")
    .drop(columns=["WellRow", "WellCol"])
    .rename(
        columns={
            "WellPosition": "Metadata_Experiment_Well",
            "Treatment": "Metadata_Experiment_Treatment",
            "Dose": "Metadata_Experiment_Dose",
            "Unit": "Metadata_Experiment_Unit",
            "Target": "Metadata_Experiment_Target",
            "Class": "Metadata_Experiment_Class",
            "TherapeuticCategories": "Metadata_Experiment_TherapeuticCategories",
        }
    )
)

# the parent patient's tumor type and, where measured, viability
annotation_df["Metadata_Biology_PatientTumor"] = parent_patient
patient_tumor_type = pd.read_csv(
    pathlib.Path(
        f"{root_dir}/config/patient_tumor_information/patient_tumor_information.csv"
    ),
)
annotation_df = annotation_df.merge(
    patient_tumor_type,
    how="left",
    on="Metadata_Biology_PatientTumor",
)
patient_viabilities_df = pd.read_csv(
    pathlib.Path(f"{root_dir}/config/viabilities/raw_viabilities_combined.csv").resolve(
        strict=True
    )
)
patient_viabilities_df = patient_viabilities_df.loc[
    patient_viabilities_df["Metadata_Biology_PatientTumor"] == parent_patient,
    ["Drug", "Concentration_uM", "Viability_percentage"],
]
annotation_df = annotation_df.merge(
    patient_viabilities_df,
    how="left",
    left_on=["Metadata_Experiment_Treatment", "Metadata_Experiment_Dose"],
    right_on=["Drug", "Concentration_uM"],
).drop(columns=["Drug", "Concentration_uM"])
annotation_df = annotation_df.rename(
    columns={"Viability_percentage": "Metadata_Experiment_ViabilityPercentage"}
)

# the profiles use the z-step dataset's own name
annotation_df["Metadata_Biology_PatientTumor"] = patient


# ## Pathing

# In[ ]:


sc_merged_path = pathlib.Path(
    f"{profile_base_dir}/data/{patient}/{image_based_profiles_subparent_name}/2.combined_profiles/sc.parquet"
).resolve(strict=True)
organoid_merged_path = pathlib.Path(
    f"{profile_base_dir}/data/{patient}/{image_based_profiles_subparent_name}/2.combined_profiles/organoid.parquet"
).resolve(strict=True)

# output path
sc_annotated_output_path = pathlib.Path(
    f"{profile_base_dir}/data/{patient}/{image_based_profiles_subparent_name}/3.annotated_profiles/sc_anno.parquet"
).resolve()
organoid_annotated_output_path = pathlib.Path(
    f"{profile_base_dir}/data/{patient}/{image_based_profiles_subparent_name}/3.annotated_profiles/organoid_anno.parquet"
).resolve()
organoid_annotated_output_path.parent.mkdir(parents=True, exist_ok=True)

# In[ ]:


# read data
sc_merged = pd.read_parquet(sc_merged_path)
organoid_merged = pd.read_parquet(organoid_merged_path)

z_steps = organoid_merged["Metadata_Experiment_ZStep"].dropna().astype(float).unique()
if len(z_steps) != 1:
    raise ValueError(f"Expected one z-step size for {patient}, found {sorted(z_steps)}")
z_resolution_um = z_steps[0]

# In[ ]:


sc_merged["image_set"] = (
    sc_merged["Metadata_Experiment_WellID"].astype(str)
    + "_"
    + sc_merged["Metadata_Imaging_FieldID"].astype(str)
)
organoid_merged["image_set"] = (
    organoid_merged["Metadata_Experiment_WellID"].astype(str)
    + "_"
    + organoid_merged["Metadata_Imaging_FieldID"].astype(str)
)

sc_merged["Well"] = sc_merged["image_set"].str.split("-").str[0]
organoid_merged["Well"] = organoid_merged["image_set"].str.split("-").str[0]

# In[ ]:


sc_merged = pd.merge(
    left=sc_merged,
    right=annotation_df,
    how="left",
    left_on=["Metadata_Experiment_WellID", "Metadata_Biology_PatientTumor"],
    right_on=["Metadata_Experiment_Well", "Metadata_Biology_PatientTumor"],
)
organoid_merged = pd.merge(
    left=organoid_merged,
    right=annotation_df,
    how="left",
    left_on=["Metadata_Experiment_WellID", "Metadata_Biology_PatientTumor"],
    right_on=["Metadata_Experiment_Well", "Metadata_Biology_PatientTumor"],
)


# ### Get single cell counts per well and organoid counts per well

# In[ ]:


sc_merged["Metadata_WellSingleCellCount"] = sc_merged.groupby("Well")[
    "image_set"
].transform("count")
organoid_merged["Metadata_WellOrganoidCount"] = organoid_merged.groupby("Well")[
    "image_set"
].transform("count")

# In[ ]:


column_rename_mapping = {
    "patient": "PatientTumor",
    "image_set": "WellFOV",
    "object_id": "ObjectID",
}

# rename columns for consistency across profiles
sc_merged.rename(columns=column_rename_mapping, inplace=True)
organoid_merged.rename(columns=column_rename_mapping, inplace=True)

# In[ ]:


# Promote spatial coordinate columns to Metadata_Location_* so they are excluded
# from normalization and feature selection in downstream steps.
# Intensity-based location columns (MinX/MaxX etc. from intensity measurements)
# are dropped entirely — only VolumeSizeShape-derived coordinates are kept.

organoid_location_features = [
    x
    for x in organoid_merged.columns
    if (
        (
            "volume" in (xl := x.lower())
            and any(k in xl for k in ("max", "min", "center"))
        )
        or (
            "intensity" in xl
            and any(
                k in xl for k in ("maxx", "minx", "maxy", "miny", "maxz", "minz", "cmi")
            )
        )
    )
]

sc_location_features = [
    x
    for x in sc_merged.columns
    if (
        (
            "volume" in (xl := x.lower())
            and any(k in xl for k in ("max", "min", "center"))
        )
        or (
            "intensity" in xl
            and any(
                k in xl for k in ("maxx", "minx", "maxy", "miny", "maxz", "minz", "cmi")
            )
        )
    )
]
# drop the intensity location features
sc_merged.drop(
    columns=[col for col in sc_location_features if "intensity" in col.lower()],
    inplace=True,
)
organoid_merged.drop(
    columns=[col for col in organoid_location_features if "intensity" in col.lower()],
    inplace=True,
)
# remove the intensity location features from the list of features
sc_location_features = [
    col for col in sc_location_features if "intensity" not in col.lower()
]
organoid_location_features = [
    col for col in organoid_location_features if "intensity" not in col.lower()
]
_ = [
    organoid_merged.rename(
        columns={
            feature: f"Metadata_Location_{feature.split('_')[0]}_{feature.split('_')[-1]}"
        },
        inplace=True,
    )
    for feature in organoid_location_features
]
_ = [
    sc_merged.rename(
        columns={
            feature: f"Metadata_Location_{feature.split('_')[0]}_{feature.split('_')[-1]}"
        },
        inplace=True,
    )
    for feature in sc_location_features
]

# In[ ]:


sc_neighbors_features = [col for col in sc_merged.columns if "neighbors" in col.lower()]
# replace "Object_Channel with Metadata_"
_ = [
    sc_merged.rename(
        columns={feature: f"Metadata_Neighbors_{feature.replace('_', '')}"},
        inplace=True,
    )
    for feature in sc_neighbors_features
]

# In[ ]:


metadata_features_list = [
    "PatientTumor",
    "Tumor",
    "ObjectID",
    "Well",
    "Treatment",
    "Dose",
    "Unit",
    "WellFOV",
    "ParentOrganoid",
    "OrganoidSingleCellCount",
    "Target",
    "Class",
    "TherapeuticCategories",
]
# prepend "Metadata_" to metadata features
sc_merged = sc_merged.rename(
    columns={
        col: f"Metadata_{col}"
        for col in metadata_features_list
        if not f"Metadata_{col}" in sc_merged.columns
    }
)
organoid_merged = organoid_merged.rename(
    columns={
        col: f"Metadata_{col}"
        for col in metadata_features_list
        if not f"Metadata_{col}" in organoid_merged.columns
    }
)

# add microscope metadata
for _df in (sc_merged, organoid_merged):
    _df["Metadata_MicroscopeType"] = "spinning disk confocal"
    _df["Metadata_MicroscopeName"] = "Discover Echo"
    _df["Metadata_Magnification"] = "60x"
    _df["Metadata_XResolutionUm"] = 0.101
    _df["Metadata_YResolutionUm"] = 0.101
    _df["Metadata_ZResolutionUm"] = z_resolution_um

# In[ ]:


# Sub-categorize all Metadata_* columns into four namespaces:
#   Biology_    — patient/tumor identity (who the sample came from)
#   Experiment_ — treatment, well, and drug annotation (what was done)
#   Object_     — per-object identifiers and counts (what object this row represents)
#   Microscopy_ — instrument and acquisition parameters (how it was imaged)
# Metadata_Location_* and Metadata_Neighbors_* were already renamed in earlier cells.
# After renaming, all Metadata_* columns are moved to the front and rows are sorted.
biology_features = [
    "Metadata_PatientTumor",
    "Metadata_Patient",
    "Metadata_Tumor",
]
experiment_features = [
    "Metadata_Treatment",
    "Metadata_Dose",
    "Metadata_Unit",
    "Metadata_Well",
    "Metadata_WellFOV",
    "Metadata_Target",
    "Metadata_Class",
    "Metadata_TherapeuticCategories",
]
object_features = [
    "Metadata_ObjectID",
    "Metadata_ParentOrganoid",
    "Metadata_SingleCellCount",
    "Metadata_WellSingleCellCount",
    "Metadata_OrganoidSingleCellCount",
]
microscopy_features = [
    "Metadata_MicroscopeType",
    "Metadata_MicroscopeName",
    "Metadata_Magnification",
    "Metadata_XResolutionUm",
    "Metadata_YResolutionUm",
    "Metadata_ZResolutionUm",
]

# Build rename mapping once
rename_map = {}
for col in biology_features:
    rename_map[col] = col.replace("Metadata_", "Metadata_Biology_")
for col in experiment_features:
    rename_map[col] = col.replace("Metadata_", "Metadata_Experiment_")
for col in object_features:
    rename_map[col] = col.replace("Metadata_", "Metadata_Object_")
for col in microscopy_features:
    rename_map[col] = col.replace("Metadata_", "Metadata_Microscopy_")


# Apply once to each dataframe, keeping only renames whose source column exists
# in that dataframe and whose target name is not already present (e.g. don't
# rename Metadata_Well into an existing Metadata_Experiment_Well)
for _df in (sc_merged, organoid_merged):
    _df.rename(
        columns={
            k: v
            for k, v in rename_map.items()
            if k in _df.columns and v not in _df.columns
        },
        inplace=True,
    )

# move all metadata columns to the front by sorting columns based on the prefix "Metadata_"
sc_merged = sc_merged[
    sorted(sc_merged.columns, key=lambda x: (not x.startswith("Metadata_"), x))
]
organoid_merged = organoid_merged[
    sorted(organoid_merged.columns, key=lambda x: (not x.startswith("Metadata_"), x))
]
# if old prefix columns exist, drop them
old_prefixes = [
    "Metadata_PatientTumor",
    "Metadata_Treatment",
    "Metadata_Dose",
    "Metadata_Unit",
    "Metadata_Well",
    "Metadata_WellFOV",
    "Metadata_Target",
    "Metadata_Class",
    "Metadata_TherapeuticCategories",
    "Metadata_ObjectID",
    "Metadata_ParentOrganoid",
    "Metadata_SingleCellCount",
    "Metadata_WellSingleCellCount",
    "Metadata_OrganoidSingleCellCount",
    "Metadata_MicroscopeType",
    "Metadata_MicroscopeName",
    "Metadata_Magnification",
    "Metadata_XResolutionUm",
    "Metadata_YResolutionUm",
    "Metadata_ZResolutionUm",
]
sc_merged = sc_merged.drop(columns=[col for col in old_prefixes if col in sc_merged])
organoid_merged = organoid_merged.drop(
    columns=[col for col in old_prefixes if col in organoid_merged]
)
# drop duplicate columns if they exist
sc_merged = sc_merged.loc[:, ~sc_merged.columns.duplicated()]
organoid_merged = organoid_merged.loc[:, ~organoid_merged.columns.duplicated()]

# In[ ]:


# save annotated profiles
sc_merged.to_parquet(sc_annotated_output_path, index=False)
organoid_merged.to_parquet(organoid_annotated_output_path, index=False)
print(f"Annotated single-cell profile shape: {sc_merged.shape}")
print(f"Annotated organoid profile shape: {organoid_merged.shape}")
