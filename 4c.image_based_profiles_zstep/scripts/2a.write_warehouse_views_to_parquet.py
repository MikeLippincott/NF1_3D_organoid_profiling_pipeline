#!/usr/bin/env python
# coding: utf-8

# # 2a. Write warehouse views to parquet (single z-step image set)
#
# ## Purpose
# Convert one image set (`patient`, `well_fov`, `mask_group`) from the z-step ZEDProfiler
# warehouse into the parquet files that step 3 reads.
#
# 1. Read the image set's Nuclei/Cell/Cytoplasm/Organoid parquet files from `warehouse_dir/profiles/`.
# 2. For NF0037, replace the Mito features with the ones from step 1.
# 3. Merge Nuclei/Cell/Cytoplasm into one single-cell table on
#    `Metadata_Imaging_ImageID` + `Metadata_Object_ObjectID`.
# 4. Write `sc_profiles_<well_fov>.parquet` and `organoid_profiles_<well_fov>.parquet`.
#
# Copied from `4.processing_image_based_profiles`. The other change is the mask group: the z-step
# warehouse has two sets of masks per image set, `native` (segmented at each z-step) and
# `from_0_1um` (segmented at 0.1 um, then subsampled).
#
# ## Outputs
# `data/<patient>/<image_based_profiles_subparent_name>/0.converted_profiles/<well_fov>/`

# In[ ]:


import argparse
import re
from pathlib import Path

import pandas as pd
from image_analysis_3D.file_utils.notebook_init_utils import (
    bandicoot_check,
    init_notebook,
)

root_dir, in_notebook = init_notebook()

image_base_dir = bandicoot_check(
    Path("~/mnt/bandicoot/NF1_organoid_data").expanduser().resolve(), root_dir
)

# In[ ]:


if not in_notebook:
    parser = argparse.ArgumentParser()
    parser.add_argument("--warehouse_dir", required=True, type=Path)
    parser.add_argument("--patient", required=True)
    parser.add_argument("--well_fov", required=True, help="e.g. 'B10-1'")
    parser.add_argument("--image_based_profiles_subparent_name", required=True)
    parser.add_argument("--mask_group", required=True, choices=["native", "from_0_1um"])
    args = parser.parse_args()
    warehouse_dir = args.warehouse_dir
    patient = args.patient
    well_fov = args.well_fov
    image_based_profiles_subparent_name = args.image_based_profiles_subparent_name
    mask_group = args.mask_group

else:
    warehouse_dir = (
        image_base_dir
        / "data"
        / "zstep_zedprofiler_results"
        / "nf1-zstep-run-1"
        / "warehouse"
    ).resolve(strict=True)
    patient = "NF0037_T1-Z-0.5"
    well_fov = "F4-2"
    image_based_profiles_subparent_name = "image_based_profiles_native"
    mask_group = "native"

# In[ ]:


# Per the project's metadata naming convention
# (docs/RFC-2119-Feature-Naming-Convention.md section 2.2), a metadata
# column's category -- the `<featurecategory>` in
# `Metadata_<featurecategory>_<featurename>` -- says whether it describes
# the sample/experiment/imaging session as a whole (shared, identical
# regardless of which compartment table it's read from: a patient, plate,
# well, field, or image doesn't change because you're looking at Nuclei
# instead of Cell) or the specific compartment/segmentation that produced
# this row (Metadata_Compartment itself, and the Segmentation_* fields
# describing how *that* compartment was segmented -- genuinely different
# per compartment). Matched by category prefix rather than a hardcoded list
# of exact column names, so a newly added Biology/Experiment/Imaging field
# is picked up automatically instead of silently leaking through
# unexcluded and colliding with Nuclei's own copy of the same name.
_SHARED_METADATA_PREFIXES = (
    "Metadata_Biology_",
    "Metadata_Experiment_",
    "Metadata_Imaging_",
)
_PER_COMPARTMENT_METADATA_PREFIXES = (
    "Metadata_Compartment",
    "Metadata_Segmentation_",
)

# The mask group is the same for every compartment, so
# the single-cell table keeps the Nuclei copy.
_MASK_GROUP_PREFIX = "Metadata_Segmentation_MaskGroup"

# Both are join keys for the Nuclei/Cell/Cytoplasm merge below, so they're
# kept out of each table's own drop list even where the dedup logic above
# would otherwise exclude them (Metadata_Imaging_ImageID falls under the
# shared-metadata prefix; Metadata_Object_ObjectID is excluded from
# Cell/Cytoplasm explicitly, same as the pilot's own SQL EXCLUDE) --
# pandas' merge(on=...) needs a column present on both sides to join on
# it, then naturally collapses the two sides to one copy, equivalent to
# the SQL joining on columns excluded from its own SELECT list.
_JOIN_KEYS = ["Metadata_Imaging_ImageID", "Metadata_Object_ObjectID"]


def parse_well_fov(well_fov: str) -> tuple[str, str]:
    """Split e.g. "F4-2" into ("F4", "2") and "E4-1-0" into ("E4", "1-0")."""
    match = re.match(r"^([A-Ha-h][0-9]{1,2})[-_]?(.+)$", well_fov)
    if not match:
        raise ValueError(f"Unexpected well-FOV name: {well_fov}")
    return match.group(1).upper(), str(match.group(2))


def image_id(patient: str, well: str, field: str, mask_group: str) -> str:
    """Same convention as build_manifest.py's own image_id(patient, plate,
    well, field), with plate == patient for this dataset. The z-step warehouse
    adds the mask group, because it has two sets of masks per image set."""
    return "__".join([patient, patient, well, f"F{field}", f"maskgroup_{mask_group}"])


def replace_mito(profile: pd.DataFrame, mito_path: Path) -> pd.DataFrame:
    """Replace the Mito columns with the ones from step 1, matched by object ID."""
    mito = pd.read_parquet(mito_path).set_index("Metadata_Object_ObjectID")
    # the channel is the second part of a feature name, e.g. Mito or DNA-Mito
    mito_columns = [
        column
        for column in profile.columns
        if not column.startswith("Metadata_")
        and "Mito" in column.split("_")[1].split("-")
    ]
    object_ids = profile["Metadata_Object_ObjectID"]
    if set(mito.index) != set(object_ids) or set(mito.columns) != set(mito_columns):
        raise ValueError(f"{mito_path} does not match the warehouse profile")
    profile = profile.copy()
    profile[mito_columns] = mito.loc[object_ids, mito_columns].to_numpy()
    return profile


def load_from_warehouse(
    warehouse_dir: Path,
    patient: str,
    well: str,
    field: str,
    mask_group: str,
    mito_dir: Path | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read one image set's compartment parquet files directly by path and
    merge Nuclei/Cell/Cytoplasm into one single-cell profile table, the
    same shape step 2 (the code being bypassed here) originally produced.
    """
    iid = image_id(patient, well, field, mask_group)
    profiles_dir = warehouse_dir / "profiles"
    nuclei = pd.read_parquet(profiles_dir / "nuclei_profiles" / f"{iid}.parquet")
    cell = pd.read_parquet(profiles_dir / "cell_profiles" / f"{iid}.parquet")
    cytoplasm = pd.read_parquet(profiles_dir / "cytoplasm_profiles" / f"{iid}.parquet")
    organoid_df = pd.read_parquet(profiles_dir / "organoid_profiles" / f"{iid}.parquet")

    if mito_dir is not None:
        nuclei = replace_mito(nuclei, mito_dir / "nuclei.parquet")
        cell = replace_mito(cell, mito_dir / "cell.parquet")
        cytoplasm = replace_mito(cytoplasm, mito_dir / "cytoplasm.parquet")
        organoid_df = replace_mito(organoid_df, mito_dir / "organoid.parquet")

    shared = {
        column
        for column in nuclei.columns
        if column.startswith(_SHARED_METADATA_PREFIXES)
    }
    nuclei_kept = nuclei.drop(
        columns=[
            column
            for column in nuclei.columns
            if column.startswith(_PER_COMPARTMENT_METADATA_PREFIXES)
            and not column.startswith(_MASK_GROUP_PREFIX)
        ]
    )
    cell_exclude = (
        (shared & set(cell.columns))
        | {"Metadata_Object_ObjectID"}
        | {
            column
            for column in cell.columns
            if column.startswith(_PER_COMPARTMENT_METADATA_PREFIXES)
        }
    )
    cytoplasm_exclude = (
        (shared & set(cytoplasm.columns))
        | {"Metadata_Object_ObjectID"}
        | {
            column
            for column in cytoplasm.columns
            if column.startswith(_PER_COMPARTMENT_METADATA_PREFIXES)
        }
    )
    cell_kept = cell.drop(
        columns=[column for column in cell_exclude if column not in _JOIN_KEYS]
    )
    cytoplasm_kept = cytoplasm.drop(
        columns=[column for column in cytoplasm_exclude if column not in _JOIN_KEYS]
    )

    sc_df = nuclei_kept.merge(cell_kept, on=_JOIN_KEYS, how="inner")
    sc_df = sc_df.merge(cytoplasm_kept, on=_JOIN_KEYS, how="inner")
    return sc_df, organoid_df


# In[ ]:


well, field = parse_well_fov(well_fov)
# the warehouse has the wrong Mito features for NF0037 (see step 1)
mito_dir = (
    image_base_dir / "data" / patient / "recomputed_mito" / mask_group / well_fov
    if patient.startswith("NF0037")
    else None
)
sc_df, organoid_df = load_from_warehouse(
    warehouse_dir.resolve(strict=True), patient, well, field, mask_group, mito_dir
)

outdir = (
    image_base_dir
    / "data"
    / patient
    / image_based_profiles_subparent_name
    / "0.converted_profiles"
    / well_fov
)
outdir.mkdir(parents=True, exist_ok=True)

sc_df.to_parquet(outdir / f"sc_profiles_{well_fov}.parquet", index=False)
organoid_df.to_parquet(outdir / f"organoid_profiles_{well_fov}.parquet", index=False)
print(
    "NF1_IBP_ZSTEP_INPUTS_OK "
    f"patient={patient} well_fov={well_fov} "
    f"sc_rows={sc_df.shape[0]} sc_cols={sc_df.shape[1]} "
    f"organoid_rows={organoid_df.shape[0]} outdir={outdir}"
)
