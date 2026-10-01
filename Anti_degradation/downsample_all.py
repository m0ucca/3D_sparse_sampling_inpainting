#!/usr/bin/env python3

import json
from pathlib import Path


ROOT = Path("/media/rishabh/Extreme SSD/anti_degradation/subvolumes")

JSON_FILES = {
    "train": "patch_coordinates_train_128.json",
    "val": "patch_coordinates_val_128.json",
    "test": "patch_coordinates_test_128_overlap_10.json",
}


def get_available_volume_ids(folder):
    """Get volume IDs from HDF5 files in a folder."""
    volume_ids = set()

    for path in folder.glob("*.h5"):
        name = path.stem

        if name.endswith("_degraded"):
            name = name[:-9]

        volume_ids.add(name)

    return volume_ids


for split, json_name in JSON_FILES.items():

    json_path = ROOT / split / json_name
    degraded_dir = ROOT / split / "degraded"

    if not json_path.exists():
        print(f"\nSkipping {split}: JSON not found")
        print(json_path)
        continue

    if not degraded_dir.exists():
        print(f"\nSkipping {split}: degraded directory not found")
        print(degraded_dir)
        continue

    with open(json_path, "r") as f:
        data = json.load(f)

    available_volume_ids = get_available_volume_ids(degraded_dir)

    original_count = len(data)

    filtered_data = [
        item
        for item in data
        if item["volume_id"] in available_volume_ids
    ]

    removed_count = original_count - len(filtered_data)

    # Backup original JSON once.
    backup_path = json_path.with_suffix(".json.backup")

    if not backup_path.exists():
        with open(backup_path, "w") as f:
            json.dump(data, f, indent=4)

    # Save filtered JSON.
    with open(json_path, "w") as f:
        json.dump(filtered_data, f, indent=4)

    original_volumes = {item["volume_id"] for item in data}
    remaining_volumes = {item["volume_id"] for item in filtered_data}
    removed_volumes = original_volumes - remaining_volumes

    print(f"\n{'=' * 60}")
    print(f"{split.upper()}")
    print(f"{'=' * 60}")
    print(f"JSON:                    {json_path}")
    print(f"Available degraded:      {len(available_volume_ids)} volumes")
    print(f"Volumes in JSON before:  {len(original_volumes)}")
    print(f"Volumes in JSON after:   {len(remaining_volumes)}")
    print(f"Patch entries before:    {original_count}")
    print(f"Patch entries after:     {len(filtered_data)}")
    print(f"Removed patch entries:   {removed_count}")

    if removed_volumes:
        print("\nRemoved volumes:")
        for volume_id in sorted(removed_volumes):
            print(f"  {volume_id}")

    print(f"\nBackup:")
    print(f"  {backup_path}")