import argparse
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from image_analysis_3D.file_utils.notebook_init_utils import (
    bandicoot_check,
    init_notebook,
)
from zedprofiler.featurization import texture
from zedprofiler.IO.loading_classes import ImageSetConfig, ImageSetLoader, ObjectLoader

root_dir, in_notebook = init_notebook()

image_base_dir = bandicoot_check(
    Path("~/mnt/bandicoot/NF1_organoid_data").expanduser().resolve(), root_dir
)

if not in_notebook:
    parser = argparse.ArgumentParser()
    parser.add_argument("--patient", required=True)
    parser.add_argument("--well_fov", required=True, help="e.g. 'F4-2'")
    parser.add_argument("--image_based_profiles_subparent_name", required=True)
    parser.add_argument("--mask_group", required=True, choices=["native", "from_0_1um"])
    parser.add_argument("--processes", type=int, default=8)
    args = parser.parse_args()
    patient = args.patient
    well_fov = args.well_fov
    image_based_profiles_subparent_name = args.image_based_profiles_subparent_name
    mask_group = args.mask_group
    processes = args.processes
else:
    patient = "NF0037_T1-Z-0.5"
    well_fov = "F4-2"
    image_based_profiles_subparent_name = "image_based_profiles_native"
    mask_group = "native"
    processes = 8

CHANNELS = {"DNA": "405", "ER": "488", "AGP": "555", "Mito": "640"}
COMPARTMENTS = ["Nuclei", "Cell", "Cytoplasm", "Organoid"]
MASK_DIRS = {
    "native": "segmentation_masks",
    "from_0_1um": "segmentation_masks_from_0_1um_adjusted",
}
XY_SPACING = 0.1  # um, as in the z-step ZEDProfiler run
GRAY_LEVEL = 257  # 8-bit value n is stored as 257 * n

z_spacing = float(patient.split("-Z-")[1])
if z_spacing == XY_SPACING:
    raise ValueError("The 0.1 um data is not interpolated; use its texture as it is")

interpolate = texture.resample_to_isotropic


def interpolate_and_round(
    image: np.ndarray, anisotropy_factor: float, order: int = 3
) -> np.ndarray:
    """ZEDProfiler's interpolation, with the values rounded to 8-bit gray levels."""
    interpolated = interpolate(image, anisotropy_factor=anisotropy_factor, order=order)
    if image.dtype == bool:  # the object mask
        return interpolated
    return np.clip(np.rint(interpolated / GRAY_LEVEL), 0, 255) * GRAY_LEVEL


texture.resample_to_isotropic = interpolate_and_round

data_dir = image_base_dir / "data" / patient
images = {
    channel: tifffile.imread(
        data_dir / "zstack_images" / well_fov / f"{well_fov}_{code}.tif"
    )
    for channel, code in CHANNELS.items()
}
masks = {
    compartment: tifffile.imread(
        data_dir / MASK_DIRS[mask_group] / well_fov / f"{compartment.lower()}_mask.tiff"
    )
    for compartment in COMPARTMENTS
}
for channel, image in images.items():
    if (image % GRAY_LEVEL).any():
        raise ValueError(f"{patient} {well_fov} {channel} is not an 8-bit image")


def compute_channel_texture(compartment: str, channel: str) -> pd.DataFrame:
    loader = ImageSetLoader(
        image_set_path=None,
        label_set_path=None,
        image_set_array=images[channel],
        label_set_array=masks[compartment],
        anisotropy_spacing=(z_spacing, XY_SPACING, XY_SPACING),
        channel_mapping={channel: channel, compartment: compartment},
        config=ImageSetConfig(
            image_set_name=f"{patient}_{well_fov}",
            raw_image_key_name=list(CHANNELS),
            label_key_name=[compartment],
        ),
    )
    features = texture.compute_texture(
        object_loader=ObjectLoader(
            image_set_loader=loader,
            channel_name=channel,
            compartment_name=compartment,
        ),
        distance=3,
        grayscale=256,
    )
    return features.set_index("Metadata_Object_ObjectID").filter(like="_Texture_")


output_dir = data_dir / image_based_profiles_subparent_name / "0.texture" / well_fov
output_dir.mkdir(parents=True, exist_ok=True)

# G5-1-0 has no nuclei, so it has no cells either
compartments = [compartment for compartment in COMPARTMENTS if masks[compartment].any()]
tasks = [(compartment, channel) for compartment in compartments for channel in CHANNELS]
# forked processes share the images instead of copying them
with multiprocessing.get_context("fork").Pool(processes) as pool:
    results = dict(
        zip(tasks, pool.starmap(compute_channel_texture, tasks, chunksize=1))
    )

for compartment in compartments:
    features = pd.concat(
        [results[compartment, channel] for channel in CHANNELS], axis=1
    )
    features.reset_index().to_parquet(
        output_dir / f"{compartment.lower()}.parquet", index=False
    )
    print(f"{patient} {well_fov} {mask_group} {compartment}: {features.shape}")
