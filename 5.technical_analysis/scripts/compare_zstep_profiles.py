#!/usr/bin/env python
# coding: utf-8

# # Compare profiles between z-step sizes
#
# This notebook asks how much the image-based profiles change when the z-step size goes from
# 0.1 um to 0.2, 0.5 and 1 um. The 0.1 um data is the reference.
#
# It reads the profiles from `4c.image_based_profiles_zstep`, so run that module first. There are two
# mask groups:
#
# - `from_0_1um`: the 0.1 um masks, subsampled to each z-step. Object IDs match between z-steps, so the
#   **same cell** can be compared with itself. This shows the effect of z-step size on the features alone.
# - `native`: segmented again at each z-step. Objects do not match, so only groups of cells can be
#   compared. This shows the effect on segmentation and features together.
#
# | Section | Question | Mask group |
# |---|---|---|
# | 1 | How many objects are there? | both |
# | 2 | Does a cell or organoid keep its profile? | `from_0_1um` |
# | 3 | Which features keep their ranking of the cells? | `from_0_1um` |
# | 4 | Which features shift in value? | `from_0_1um` |
# | 5 | Does the Rapamycin vs. DMSO difference stay the same? | both |
# | 6 | Do the z-steps separate in a UMAP? | both |
#
# Sections 2, 5 and 6 use normalized profiles. Each z-step was normalized on its own, which removes
# average shifts. Section 4 uses the profiles from before normalization to show those shifts.
#
# **Outputs:** figures in `../figures/zstep_profile_comparison/` and tables in `../processed_data/zstep_profile_*.parquet`.

# In[1]:


import os
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import umap
from image_analysis_3D.file_utils.notebook_init_utils import (
    bandicoot_check,
    init_notebook,
)

root_dir, in_notebook = init_notebook()

profile_base_dir = bandicoot_check(
    pathlib.Path(os.path.expanduser("~/mnt/bandicoot/NF1_organoid_data")).resolve(),
    root_dir,
)

# In[2]:


processed_data_dir = root_dir / "5.technical_analysis" / "processed_data"
processed_data_dir.mkdir(parents=True, exist_ok=True)
figures_dir = root_dir / "5.technical_analysis" / "figures" / "zstep_profile_comparison"
figures_dir.mkdir(parents=True, exist_ok=True)

REFERENCE_STEP = 0.1
COARSER_STEPS = [0.2, 0.5, 1.0]
Z_STEPS = [REFERENCE_STEP, *COARSER_STEPS]
MASK_GROUPS = ["from_0_1um", "native"]
LEVELS = {"sc": "single cell", "organoid": "organoid"}
RANDOM_SEED = 0
VALUE_LIMIT = 10  # limit for normalized values, in DMSO standard deviations

PATIENT = "Metadata_Biology_PatientID"
Z_STEP = "Metadata_Experiment_ZStep"
TREATMENT = "Metadata_Experiment_Treatment"
# identifies the same object at every z-step (from_0_1um masks only)
OBJECT_KEY = [PATIENT, "Metadata_Experiment_WellFOV", "Metadata_Object_ObjectID"]

# z-step size is ordered, so it gets one hue from light to dark
Z_STEP_PALETTE = dict(zip(Z_STEPS, ["#0e3d7e", "#1b64be", "#519ced", "#84b9f3"]))
MASK_GROUP_PALETTE = {"from_0_1um": "#257de0", "native": "#f47230"}

sns.set_theme(style="whitegrid", context="notebook")


def save_figure(figure: plt.Figure, name: str) -> None:
    figure.savefig(figures_dir / f"{name}.png", dpi=300, bbox_inches="tight")


def get_features(df: pd.DataFrame) -> list[str]:
    return [column for column in df.columns if not column.startswith("Metadata_")]


# ## Load the profiles
#
# Normalized values are limited to +/- 10. Some granularity and texture features have a very small spread
# in DMSO, so a few cells get values of 100 or more. Without the limit, about four features decide the
# result of section 5 at 1 um.

# In[3]:


normalized = {}  # every feature, normalized within each z-step
selected_features = {}  # features selected across the z-steps
for level in LEVELS:
    for mask_group in MASK_GROUPS:
        combined_dir = profile_base_dir / "data" / f"all_zstep_profiles_{mask_group}"
        normalized[level, mask_group] = pd.read_parquet(
            combined_dir
            / "0.normalized_profiles"
            / f"{level}_norm_norm_profile.parquet"
        )
    # use one feature set for both mask groups, so that they are comparable
    feature_selected = pd.read_parquet(
        profile_base_dir
        / "data"
        / "all_zstep_profiles_from_0_1um"
        / "1.feature_selected_profiles"
        / f"{level}_norm_fs_profiles.parquet"
    )
    selected_features[level] = [
        feature
        for feature in get_features(feature_selected)
        if all(normalized[level, m][feature].notna().all() for m in MASK_GROUPS)
    ]
    # a few extreme values would otherwise decide every correlation and mean below
    for mask_group in MASK_GROUPS:
        df = normalized[level, mask_group]
        values = df[selected_features[level]].astype(float)
        print(
            f"{level}, {mask_group}: "
            f"{(values.abs() > VALUE_LIMIT).to_numpy().mean():.2%} of values limited"
        )
        df[selected_features[level]] = values.clip(-VALUE_LIMIT, VALUE_LIMIT)
    print(
        f"{level}: {len(get_features(normalized[level, 'native']))} features, "
        f"{len(selected_features[level])} selected"
    )


# ## 1. Number of objects
#
# These are the objects left after step 8 of module 4c, which drops objects with more than 20% missing
# features.

# In[4]:


counts = pd.concat(
    [
        df.groupby([PATIENT, TREATMENT, Z_STEP])
        .size()
        .rename("objects")
        .reset_index()
        .assign(level=LEVELS[level], mask_group=mask_group)
        for (level, mask_group), df in normalized.items()
    ],
    ignore_index=True,
)
counts.to_parquet(processed_data_dir / "zstep_profile_object_counts.parquet")
counts.pivot_table(
    index=["level", "mask_group", PATIENT, TREATMENT], columns=Z_STEP, values="objects"
).astype(int)


# ## 2. Does an object keep its profile?
#
# For each object that exists at all four z-steps, this compares its 0.1 um profile with:
#
# - **Same object:** its own profile at the coarser z-step.
# - **Other objects:** the profiles of the other objects of that patient at the coarser z-step (median correlation).
#
# *Matched* is the share of objects whose most similar profile at the coarser z-step is their own.

# In[5]:


def align_objects(df: pd.DataFrame, features: list[str]) -> dict[float, pd.DataFrame]:
    """Return one table per z-step with the same objects in the same order."""
    by_step = {
        step: df.loc[df[Z_STEP] == step].set_index(OBJECT_KEY)[features].astype(float)
        for step in Z_STEPS
    }
    shared = by_step[REFERENCE_STEP].index
    for step in COARSER_STEPS:
        shared = shared.intersection(by_step[step].index)
    shared = shared.sort_values()
    return {step: table.loc[shared] for step, table in by_step.items()}


def correlate_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pearson correlation of every row of a with every row of b."""
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return a @ b.T


# In[6]:


similarity = []
for level, level_name in LEVELS.items():
    aligned = align_objects(normalized[level, "from_0_1um"], selected_features[level])
    for patient in aligned[REFERENCE_STEP].index.unique(PATIENT):
        reference = aligned[REFERENCE_STEP].xs(patient, level=PATIENT)
        for step in COARSER_STEPS:
            correlation = correlate_rows(
                reference.to_numpy(),
                aligned[step].xs(patient, level=PATIENT).to_numpy(),
            )
            same = np.diag(correlation).copy()
            matched = correlation.argmax(axis=1) == np.arange(len(correlation))
            np.fill_diagonal(correlation, np.nan)
            similarity.append(
                reference.index.to_frame(index=False).assign(
                    level=level_name,
                    patient=patient,
                    z_step=step,
                    same_object=same,
                    other_objects=np.nanmedian(correlation, axis=1),
                    matched=matched,
                )
            )
similarity = pd.concat(similarity, ignore_index=True)
similarity.to_parquet(processed_data_dir / "zstep_profile_object_similarity.parquet")

similarity_summary = similarity.groupby(["level", "patient", "z_step"]).agg(
    objects=("matched", "size"),
    median_same_object=("same_object", "median"),
    median_other_objects=("other_objects", "median"),
    matched=("matched", "mean"),
)
similarity_summary.round(2)

# In[7]:


similarity_long = similarity.melt(
    id_vars=["level", "patient", "z_step"],
    value_vars=["same_object", "other_objects"],
    var_name="compared_with",
    value_name="correlation",
).replace({"same_object": "same object", "other_objects": "other objects"})

grid = sns.catplot(
    data=similarity_long,
    x="z_step",
    y="correlation",
    hue="compared_with",
    hue_order=["same object", "other objects"],
    palette=["#257de0", "#b5b5b5"],
    row="level",
    row_order=list(LEVELS.values()),
    col="patient",
    kind="box",
    sharex=False,  # the labels are different in each panel
    fliersize=1.5,
    height=3.6,
    aspect=1.3,
)
for (level_name, patient), ax in grid.axes_dict.items():
    summary = similarity_summary.loc[(level_name, patient)]
    ax.set_title(f"{patient}, {level_name} (n = {summary['objects'].iloc[0]})")
    ax.set_xticks(
        range(len(COARSER_STEPS)),
        [
            f"{step:g}\n{summary.loc[step, 'matched']:.0%} matched"
            for step in COARSER_STEPS
        ],
    )
grid.set_axis_labels("Z-step size (um)", "Correlation with\n0.1 um profile")
grid.legend.set_title("Compared with")
grid.figure.suptitle(
    "Similarity of each object's profile to its 0.1 um profile", y=1.03
)
grid.figure.subplots_adjust(hspace=0.45)
save_figure(grid.figure, "object_profile_similarity")
plt.show()


# ## 3. Which features keep their ranking of the cells?
#
# For each feature, this is the Spearman correlation between its 0.1 um values and its values at the
# coarser z-step, over the same cells. 1 means that the cells keep the same order. It uses the profiles
# from before normalization and all features, not only the selected ones. Correlations are calculated
# within each patient.
#
# ## 4. Which features shift in value?
#
# For the same cells, this is the mean change from 0.1 um, divided by the standard deviation of the
# 0.1 um cells. It is also calculated within each patient. A shift of 1 means that the z-step moves the
# feature as much as the typical spread between cells.

# In[8]:


annotated = pd.concat(
    [
        pd.read_parquet(
            profile_base_dir
            / "data"
            / f"{patient}_T1-Z-{step:g}"
            / "image_based_profiles_from_0_1um"
            / "3.annotated_profiles"
            / "sc_anno.parquet"
        )
        for patient in ["NF0037", "NF0055"]
        for step in Z_STEPS
    ],
    ignore_index=True,
)
# keep the cells that are in the normalized profiles
annotated = annotated.merge(
    normalized["sc", "from_0_1um"][[*OBJECT_KEY, Z_STEP]], on=[*OBJECT_KEY, Z_STEP]
)
aligned = align_objects(annotated, get_features(normalized["sc", "from_0_1um"]))

feature_comparison = []
for patient in aligned[REFERENCE_STEP].index.unique(PATIENT):
    reference = aligned[REFERENCE_STEP].xs(patient, level=PATIENT)
    reference_sd = reference.std()
    # a constant feature has no ranking and no spread
    reference_sd = reference_sd.where(reference.nunique() > 1)
    for step in COARSER_STEPS:
        coarser = aligned[step].xs(patient, level=PATIENT)
        feature_comparison.append(
            pd.DataFrame(
                {
                    "patient": patient,
                    "z_step": step,
                    # rank first: a Spearman correlation is the Pearson correlation of ranks
                    "spearman": reference.rank().corrwith(coarser.rank()),
                    "shift": (coarser - reference).mean() / reference_sd,
                }
            ).rename_axis("feature")
        )
feature_comparison = pd.concat(feature_comparison).reset_index()
feature_comparison[["compartment", "channel", "feature_type"]] = feature_comparison[
    "feature"
].str.split("_", n=3, expand=True)[[0, 1, 2]]
feature_comparison["absolute_shift"] = feature_comparison["shift"].abs()
feature_comparison.to_parquet(
    processed_data_dir / "zstep_profile_feature_comparison.parquet"
)
print(
    f"{len(aligned[REFERENCE_STEP])} cells at every z-step; "
    f"{feature_comparison['spearman'].isna().mean():.1%} of the correlations are undefined"
)

# In[9]:


def plot_feature_heatmap(
    value: str, title: str, label: str, name: str, **kwargs
) -> None:
    """Median over features, by feature type and compartment, one panel per patient."""
    patients = sorted(feature_comparison["patient"].unique())
    figure, axes = plt.subplots(
        1, len(patients), figsize=(13, 7), sharey=True, layout="constrained"
    )
    for ax, patient in zip(axes, patients):
        table = feature_comparison.loc[
            feature_comparison["patient"] == patient
        ].pivot_table(
            index=["feature_type", "compartment"],
            columns="z_step",
            values=value,
            aggfunc="median",
        )
        table.index = [f"{feature_type}, {comp}" for feature_type, comp in table.index]
        sns.heatmap(
            table,
            ax=ax,
            annot=True,
            fmt=".2f",
            linewidths=1,
            cbar=ax is axes[-1],
            cbar_kws={"label": label},
            **kwargs,
        )
        ax.set(title=patient, xlabel="Z-step size (um)", ylabel="")
    figure.suptitle(title)
    save_figure(figure, name)
    plt.show()


plot_feature_heatmap(
    "spearman",
    "Agreement of cell ranking with 0.1 um (median over features)",
    "Spearman correlation",
    "feature_rank_agreement",
    cmap="Blues",
    vmin=0,
    vmax=1,
)
plot_feature_heatmap(
    "absolute_shift",
    "Shift from 0.1 um before normalization (median over features)",
    "Absolute shift (0.1 um standard deviations)",
    "feature_shift",
    cmap="Oranges",
    vmin=0,
    vmax=3,
)

# In[10]:


# size and shape features one by one, because there are only a few
size_shape = feature_comparison.loc[
    feature_comparison["feature_type"] == "VolumeSizeShape"
]
size_shape.pivot_table(
    index="feature", columns=["patient", "z_step"], values=["spearman", "shift"]
).round(2)


# ## 5. Does the Rapamycin vs. DMSO difference stay the same?
#
# Only NF0055 has a treatment. The *difference profile* is the mean Rapamycin profile minus the mean DMSO
# profile at one z-step. This correlates it with the 0.1 um difference profile.
#
# There is **one well per treatment**, so this difference also contains any difference between the two
# wells. The question here is only if it is the same at each z-step, not if it is a drug effect.
#
# The `native` masks give fewer cells at coarser z-steps, and fewer cells give a noisier profile. The gray
# band shows the correlation expected from that alone: 0.1 um cells are drawn at random, as many as the
# coarser z-step has, and compared with all 0.1 um cells (95% of 500 draws). The draws come from the
# reference itself, so the band is optimistic.

# In[11]:


def difference_profile(df: pd.DataFrame) -> pd.Series:
    means = df.groupby(TREATMENT)[selected_features["sc"]].mean()
    return means.loc["Rapamycin"] - means.loc["DMSO"]


rng = np.random.default_rng(RANDOM_SEED)
difference_agreement = []
for mask_group in MASK_GROUPS:
    df = normalized["sc", mask_group]
    df = df.loc[df[PATIENT] == "NF0055"]
    reference = df.loc[df[Z_STEP] == REFERENCE_STEP]
    reference_difference = difference_profile(reference)
    reference_values = {
        treatment: group[selected_features["sc"]].to_numpy(dtype=float)
        for treatment, group in reference.groupby(TREATMENT)
    }
    for step in COARSER_STEPS:
        coarser = df.loc[df[Z_STEP] == step]
        cells = coarser[TREATMENT].value_counts()
        draws = []
        for _ in range(500):
            mean = {
                treatment: rng.choice(values, size=cells[treatment]).mean(axis=0)
                for treatment, values in reference_values.items()
            }
            draws.append(
                np.corrcoef(mean["Rapamycin"] - mean["DMSO"], reference_difference)[
                    0, 1
                ]
            )
        difference = difference_profile(coarser)
        difference_agreement.append(
            {
                "mask_group": mask_group,
                "z_step": step,
                "dmso_cells": cells["DMSO"],
                "rapamycin_cells": cells["Rapamycin"],
                "correlation": difference.corr(reference_difference),
                "expected_low": np.quantile(draws, 0.025),
                "expected_high": np.quantile(draws, 0.975),
            }
        )
difference_agreement = pd.DataFrame(difference_agreement)
difference_agreement.to_parquet(
    processed_data_dir / "zstep_profile_treatment_difference.parquet"
)
difference_agreement.round(2)

# In[12]:


figure, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True, layout="constrained")
for ax, mask_group in zip(axes, MASK_GROUPS):
    data = difference_agreement.loc[difference_agreement["mask_group"] == mask_group]
    positions = range(len(data))
    ax.fill_between(
        positions,
        data["expected_low"],
        data["expected_high"],
        color="#d9d9d9",
        label="expected from cell number",
    )
    ax.plot(
        positions,
        data["correlation"],
        marker="o",
        markersize=8,
        color=MASK_GROUP_PALETTE[mask_group],
        label="observed",
    )
    for position, correlation in zip(positions, data["correlation"]):
        ax.annotate(
            f"{correlation:.2f}",
            (position, correlation),
            xytext=(0, -16),
            textcoords="offset points",
            ha="center",
        )
    ax.set_xticks(
        positions,
        [
            f"{row.z_step:g}\n{row.dmso_cells} + {row.rapamycin_cells} cells"
            for row in data.itertuples()
        ],
    )
    ax.set(title=mask_group, xlabel="Z-step size (um), DMSO + Rapamycin cells")
    ax.set_xlim(-0.35, len(data) - 0.65)
    ax.legend(loc="lower left")
axes[0].set_ylabel("Correlation with\n0.1 um difference profile")
axes[0].set_ylim(min(0, difference_agreement["correlation"].min() - 0.15), 1.05)
figure.suptitle("NF0055: agreement of the Rapamycin vs. DMSO difference with 0.1 um")
save_figure(figure, "treatment_difference_agreement")
plt.show()


# ## 6. UMAP of the single cells
#
# One UMAP per mask group, with all z-steps together.

# In[13]:


embeddings = []
for mask_group in MASK_GROUPS:
    df = normalized["sc", mask_group]
    coordinates = umap.UMAP(
        n_neighbors=15,
        min_dist=0.1,
        random_state=RANDOM_SEED,
        n_jobs=1,
        compatibility_layout=True,
    ).fit_transform(df[selected_features["sc"]])
    embeddings.append(
        df[[*OBJECT_KEY, TREATMENT, Z_STEP]].assign(
            mask_group=mask_group, UMAP1=coordinates[:, 0], UMAP2=coordinates[:, 1]
        )
    )
embeddings = pd.concat(embeddings, ignore_index=True)
embeddings.to_parquet(processed_data_dir / "zstep_profile_umap.parquet")

grid = sns.relplot(
    data=embeddings.sample(frac=1, random_state=RANDOM_SEED),
    x="UMAP1",
    y="UMAP2",
    hue=Z_STEP,
    palette=Z_STEP_PALETTE,
    col="mask_group",
    col_order=MASK_GROUPS,
    row=PATIENT,
    row_order=["NF0037", "NF0055"],
    s=10,
    linewidth=0,
    height=4,
    facet_kws={"sharex": "col", "sharey": "col"},
)
grid.set_titles("{row_name}, {col_name}")
grid.set(xticks=[], yticks=[])
grid.legend.set_title("Z-step (um)")
sns.move_legend(grid, "center left", bbox_to_anchor=(0.86, 0.5), markerscale=2)
save_figure(grid.figure, "single_cell_umap")
plt.show()
