# Image-based profiling of the z-step warehouse

A one-off analysis: image-based profiles for the z-step ZEDProfiler run `nf1-zstep-run-1`.
The run has NF0037_T1 (2 well-FOVs) and NF0055_T1 (6 well-FOVs, 5 used) at z-steps of 0.1, 0.2, 0.5 and 1 um.

The code is copied from `4.processing_image_based_profiles` and adapted, so that module does not change for this analysis.
The steps keep their module 4 numbers.
Later fixes in module 4 do not reach this copy.

## Run

```bash
bash run_ibp_zstep.sh [warehouse directory]
```

The default warehouse is `~/mnt/bandicoot/NF1_organoid_data/data/zstep_zedprofiler_results/nf1-zstep-run-1/warehouse`.
`manifest/image_sets_index.csv` lists the 49 image sets to use. It is the list from that run without NF0055*T1 `G5-1-0`.
Logs go to `logs/<date>*<time>/`, one folder per run.

| Step                                                      | Runs once per    |
| --------------------------------------------------------- | ---------------- |
| `1.recompute_mito`                                        | NF0037 image set |
| `2a.write_warehouse_views_to_parquet`                     | image set        |
| `3.organoid_cell_relationship`                            | image set        |
| `5.combining_profiles`, `6.annotation`, `8.normalization` | z-step dataset   |
| `9.feature_selection`, `10.aggregation`                   | z-step dataset   |
| `11.combine_patients`, `12.validate_profiles`             | mask group       |

## Problems in the source data

- **NF0055_T1 `G5-1-0` is not used.** All channels are blank at every z-step, because the exported raw slices are blank.
  The microscope's own tiles (`Tile*.tif` in the raw folder) are not blank.
- **NF0037_T1 had a brightfield image as its first Mito slice.**
  `5.technical_analysis/scripts/fix_zstep_mito_first_slice.py` fixes the images, and must run before this module.
  The warehouse still has the features from the wrong slice.
  Step 1 recomputes the Mito features into `data/<patient>/recomputed_mito/`, and step 2a uses them.
  A second run uses the same files again. To recompute them, delete that folder.

## Differences from module 4

- There are no deep-learning features in the z-step warehouse.
- There is no QC. Steps 7a and 7b are not copied, and no object is dropped for a QC flag.
- Step 8 still drops objects with more than 20% missing features.
- Single cells are normalized to the DMSO cells of the same patient, z-step and mask group.
- A z-step dataset, e.g. `NF0037_T1-Z-0.5`, uses the platemap of its parent patient, `NF0037_T1`.

## Mask groups

Each mask group has its own profiles.
The 0.1 um data only exists as `native`. It is the reference for both mask groups, so it is in both sets.

| Mask group   | Masks                                               | Per dataset                        | Combined                         |
| ------------ | --------------------------------------------------- | ---------------------------------- | -------------------------------- |
| `native`     | Segmented at each z-step                            | `image_based_profiles_native/`     | `all_zstep_profiles_native/`     |
| `from_0_1um` | Segmented at 0.1 um, then subsampled to each z-step | `image_based_profiles_from_0_1um/` | `all_zstep_profiles_from_0_1um/` |

Outputs are under `NF1_organoid_data/data/`: the first in each `<patient>-Z-<step>/` folder, the second directly in `data/`.
Every profile has the z-step size in `Metadata_Experiment_ZStep` and the mask group in `Metadata_Segmentation_MaskGroup`.
