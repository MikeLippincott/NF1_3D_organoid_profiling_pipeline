import argparse
import multiprocessing
from pathlib import Path

import pandas as pd
import tifffile
from image_analysis_3D.file_utils.notebook_init_utils import (
    bandicoot_check,
    init_notebook,
)
from zedprofiler.featurization.colocalization import compute_colocalization
from zedprofiler.featurization.granularity import compute_granularity
from zedprofiler.featurization.intensity import compute_intensity
from zedprofiler.featurization.texture import compute_texture
from zedprofiler.IO.loading_classes import (
    ImageSetConfig,
    ImageSetLoader,
    ObjectLoader,
    TwoObjectLoader,
)

root_dir, in_notebook = init_notebook()

image_base_dir = bandicoot_check(
    Path("~/mnt/bandicoot/NF1_organoid_data").expanduser().resolve(), root_dir
)

if not in_notebook:
    parser = argparse.ArgumentParser()
    parser.add_argument("--patient", required=True)
    parser.add_argument("--well_fov", required=True, help="e.g. 'F4-2'")
    parser.add_argument("--mask_group", required=True, choices=["native", "from_0_1um"])
    parser.add_argument("--processes", type=int, default=8)
    args = parser.parse_args()
    patient = args.patient
    well_fov = args.well_fov
    mask_group = args.mask_group
    processes = args.processes
else:
    patient = "NF0037_T1-Z-1"
    well_fov = "F4-3"
    mask_group = "native"
    processes = 8

CHANNELS = {"DNA": "405", "ER": "488", "AGP": "555", "Mito": "640"}
COMPARTMENTS = ["Nuclei", "Cell", "Cytoplasm", "Organoid"]
MASK_DIRS = {
    "native": "segmentation_masks",
    "from_0_1um": "segmentation_masks_from_0_1um_adjusted",
}
XY_SPACING = 0.1  # um, as in the z-step ZEDProfiler run
z_spacing = float(patient.split("-Z-")[1])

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
# the images are 8-bit images stored as 16-bit (n * 257); the wrong slice is not
if (images["Mito"][0] % 257).any():
    raise ValueError(
        f"The first Mito slice of {patient} {well_fov} is wrong. "
        "Run 5.technical_analysis/scripts/fix_zstep_mito_first_slice.py first."
    )


def load_channel(compartment: str, channel: str) -> ImageSetLoader:
    return ImageSetLoader(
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


def compute_features(compartment: str, feature_type: str) -> pd.DataFrame:
    """One feature type, or the colocalization of Mito with the channel given."""
    if feature_type in CHANNELS:
        loader = load_channel(compartment, feature_type)
        loader.image_set_dict["Mito"] = images["Mito"]
        features = compute_colocalization(
            two_object_loader=TwoObjectLoader(
                image_set_loader=loader,
                compartment=compartment,
                channel1=feature_type,
                channel2="Mito",
            ),
            thr=15,
            fast_costes="Faster",
            channel1=feature_type,
            channel2="Mito",
        )
    else:
        object_loader = ObjectLoader(
            image_set_loader=load_channel(compartment, "Mito"),
            channel_name="Mito",
            compartment_name=compartment,
        )
        if feature_type == "Granularity":
            features = compute_granularity(
                object_loader=object_loader,
                radius=10,
                granular_spectrum_length=16,
                subsample_size=0.25,
                image_sample_size=0.25,
                mask_threshold=0.9,
                verbose=False,
            )
        elif feature_type == "Intensity":
            features = compute_intensity(object_loader=object_loader)
        else:
            features = compute_texture(
                object_loader=object_loader, distance=3, grayscale=256
            )
    features = pd.DataFrame(features).set_index("Metadata_Object_ObjectID")
    return features[[c for c in features.columns if not c.startswith("Metadata_")]]


output_dir = data_dir / "recomputed_mito" / mask_group / well_fov
output_dir.mkdir(parents=True, exist_ok=True)

feature_types = ["Texture", "Granularity", "Intensity", "DNA", "ER", "AGP"]
tasks = [(c, feature_type) for feature_type in feature_types for c in COMPARTMENTS]
# granularity needs about 16 GB per process at 0.1 um, so run only two at a time
granularity_tasks = [task for task in tasks if task[1] == "Granularity"]
other_tasks = [task for task in tasks if task[1] != "Granularity"]

results = {}
for task_group, n_processes in [
    (granularity_tasks, min(2, processes)),
    (other_tasks, processes),
]:
    # forked processes share the images instead of copying them
    with multiprocessing.get_context("fork").Pool(n_processes) as pool:
        results.update(
            zip(task_group, pool.starmap(compute_features, task_group, chunksize=1))
        )

for compartment in COMPARTMENTS:
    features = pd.concat([results[compartment, f] for f in feature_types], axis=1)
    features.reset_index().to_parquet(
        output_dir / f"{compartment.lower()}.parquet", index=False
    )
    print(f"{patient} {well_fov} {mask_group} {compartment}: {features.shape}")
