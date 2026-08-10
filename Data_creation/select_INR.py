import json
import random
import subprocess
from pathlib import Path
import re
from tqdm import tqdm


# ============================================================
# CONFIG
# ============================================================

data_dir = Path(
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/full"
)

output_json = Path(
    "INR_selected_volumes.json"
)

seed = 42


# ============================================================
# RANDOM SEED
# ============================================================

random.seed(seed)


# ============================================================
# FIND AND GROUP SUBVOLUMES
# ============================================================

pattern = re.compile(
    r"(c\d+_[A-Za-z]+)_subvol_(\d+)\.h5"
)


volumes = {}


for file in sorted(data_dir.glob("*.h5")):

    match = pattern.match(file.name)

    if match is None:
        continue

    main_volume = match.group(1)

    if main_volume not in volumes:
        volumes[main_volume] = []

    volumes[main_volume].append(file)



print(
    f"Found {len(volumes)} main volumes"
)



# ============================================================
# SELECT ONE SUBVOLUME PER MAIN VOLUME
# ============================================================

selection = []


for main_volume, subvolumes in sorted(volumes.items()):

    chosen = random.choice(subvolumes)

    selection.append(
        {
            "main_volume": main_volume,
            "selected_file": chosen.name,
            "path": str(chosen),
            "available_subvolumes": len(subvolumes)
        }
    )


# ============================================================
# SAVE SELECTION
# ============================================================

metadata = {

    "seed": seed,

    "num_main_volumes": len(selection),

    "selection": selection

}


with open(output_json, "w") as f:
    json.dump(
        metadata,
        f,
        indent=4
    )


print(
    f"Saved selection to {output_json}"
)



