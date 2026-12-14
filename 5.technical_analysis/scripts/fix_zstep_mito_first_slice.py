import os
import pathlib

import numpy as np
import tifffile
from image_analysis_3D.file_utils.notebook_init_utils import (
    bandicoot_check,
    init_notebook,
)

root_dir, in_notebook = init_notebook()

image_base_dir = bandicoot_check(
    pathlib.Path(os.path.expanduser("~/mnt/bandicoot/NF1_organoid_data")).resolve(),
    root_dir,
)
raw_dir = (
    image_base_dir
    / "Raw_patient_files/NF0037-T1-Z-0.1/NF0037-T1-Z-0.1/NF0037-T1-ZTEST2"
).resolve(strict=True)

Z_STEPS = ["0.1", "0.2", "0.5", "1"]
# the tile number of the first slice, from XYZPositions.txt
FIRST_TILE = {
    "F4-2": {"640": 2636, "555": 3163, "488": 3690, "405": 4217},
    "F4-3": {"640": 5271, "555": 5798, "488": 6325, "405": 6852},
}
CROP = (slice(6, 1532), slice(5, 1533))  # the part of a tile that is in a named slice


def read_tile(number: int) -> np.ndarray:
    return tifffile.imread(raw_dir / f"Tile{number:06d}.tif")[CROP]


def read_named_slice(well_fov: str, channel: str, z_slice: int) -> np.ndarray:
    return tifffile.imread(
        raw_dir
        / well_fov
        / f"NF0037-T1-ZTEST2_{channel}_Tile-0_ZS{z_slice:03d}_{well_fov}.tif"
    )


for well_fov, first_tiles in FIRST_TILE.items():
    for channel, number in first_tiles.items():
        z_slice = 1 if channel == "640" else 0
        if not np.array_equal(
            read_tile(number + z_slice), read_named_slice(well_fov, channel, z_slice)
        ):
            raise ValueError(f"{well_fov} {channel}: the tile does not match the slice")
    if not np.array_equal(
        read_named_slice(well_fov, "640", 0), read_named_slice(well_fov, "Merge", 0)
    ):
        raise ValueError(f"{well_fov}: the first Mito slice is not the merged image")

for well_fov, first_tiles in FIRST_TILE.items():
    correct_slice = read_tile(first_tiles["640"])
    # the stacking code keeps the first color of an RGB image
    wrong_slice = read_named_slice(well_fov, "640", 0)[:, :, 0]
    for z_step in Z_STEPS:
        stack_path = (
            image_base_dir
            / f"data/NF0037_T1-Z-{z_step}/zstack_images/{well_fov}/{well_fov}_640.tif"
        ).resolve(strict=True)
        first_slice = tifffile.imread(stack_path, key=0)
        if np.array_equal(first_slice, correct_slice):
            print(f"{z_step} um, {well_fov}: already correct")
            continue
        if not np.array_equal(first_slice, wrong_slice):
            raise ValueError(f"{stack_path}: unexpected first slice")
        # change only this slice in the file
        stack = tifffile.memmap(stack_path, mode="r+")
        stack[0] = correct_slice
        stack.flush()
        del stack
        if not np.array_equal(tifffile.imread(stack_path, key=0), correct_slice):
            raise ValueError(f"{stack_path}: the first slice was not written correctly")
        print(f"{z_step} um, {well_fov}: fixed")
