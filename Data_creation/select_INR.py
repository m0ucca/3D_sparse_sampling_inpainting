"""
Random Subvolume Selection for additional Baseline Evaluation
----------------------------------------------

This script selects exactly one subvolume from each main volume for
evaluation with additional baselines workflow.

Main processing stages:
1. Define the input directory and reproducibility seed.
2. Identify subvolume files using a filename pattern.
3. Group subvolumes by their corresponding main volume.
4. Randomly select one subvolume from each main volume.
5. Store the selected file and related metadata in a JSON file.

Input:
    HDF5 subvolume files following the expected naming convention.

Output:
    JSON file containing the selected subvolume for each main volume,
    together with selection metadata and the random seed.

Usage:
    python select_INR.py

    The input directory, output JSON path, and random seed are configured
    directly in the script.
"""

import json

import random

import re

from pathlib import Path


# ============================================================
# CONFIG
# ============================================================

# Define the source directory, output metadata file, and random seed.
data_dir = Path("/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/full")

output_json = Path("INR_selected_volumes.json")

seed = 42


# ============================================================
# RANDOM SEED
# ============================================================

# Set the random seed to make subvolume selection reproducible.
random.seed(seed)


# ============================================================
# FIND AND GROUP SUBVOLUMES
# ============================================================

# Define the filename pattern used to identify main volumes and subvolume IDs.
pattern = re.compile(r"(c\d+_[A-Za-z]+)_subvol_(\d+)\.h5")


# Store subvolume file paths grouped by their main volume identifier.
volumes = {}


# Iterate over all HDF5 files and group matching files by main volume.
for file in sorted(data_dir.glob("*.h5")):

    # Extract the main volume identifier and subvolume number.
    match = pattern.match(file.name)

    if match is None:

        # Ignore files that do not follow the expected naming convention.
        continue

    main_volume = match.group(1)

    # Create a new group for previously unseen main volumes.
    if main_volume not in volumes:

        volumes[main_volume] = []

    # Add the current subvolume to its corresponding main volume group.
    volumes[main_volume].append(file)


print(f"Found {len(volumes)} main volumes")


# ============================================================
# SELECT ONE SUBVOLUME PER MAIN VOLUME
# ============================================================

# Store the selected subvolume and its metadata for each main volume.
selection = []


# Iterate through all main volumes in deterministic order.
for main_volume, subvolumes in sorted(volumes.items()):

    # Randomly select exactly one available subvolume.
    chosen = random.choice(subvolumes)

    # Store the selected file and information about the available subvolumes.
    selection.append(
        {
            "main_volume": main_volume,
            "selected_file": chosen.name,
            "path": str(chosen),
            "available_subvolumes": len(subvolumes),
        }
    )


# ============================================================
# SAVE SELECTION
# ============================================================

# Store the random seed, number of main volumes, and selected files.
metadata = {"seed": seed, "num_main_volumes": len(selection), "selection": selection}


# Write the selection metadata as a human-readable JSON file.
with open(output_json, "w") as f:

    json.dump(metadata, f, indent=4)


print(f"Saved selection to {output_json}")