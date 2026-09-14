"""
Patch sampling and data loading utilities for DenseNet and diffusion training for biopsy data.

Main stages:
1. Sample patches hierarchically across main volumes and subvolumes.
2. Load HDF5 patches for the selected training mode and channel configuration.
3. Optionally provide global volumes and normalized spatial coordinates.
4. Create reproducible validation subsets.
5. Build training and validation DataLoaders.

Input:
    HDF5 full, interpolated, and optional global volumes, together with
    JSON patch-coordinate metadata.

Output:
    PyTorch datasets, samplers, and DataLoaders for training and validation.

Usage:
    from <SCRIPT_NAME> import load_and_process_data

    train_loader, val_loader, train_dataset, val_dataset = \
        load_and_process_data(
            data_root=<DATA_ROOT>,
            batch_size=<BATCH_SIZE>,
            mode=<MODE>,
            channels=<CHANNELS>,
        )

    Supported modes:
        dense
        dense_global
        diffusion
        dense_cord
        dense_global_cord
"""

import json
import os
import random
import time
from collections import defaultdict

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler


# =========================================================
# TRAINING SAMPLING LOGIC
# =========================================================
class IndependentHierarchicalSampler(Sampler):
    """Sample patches by randomly selecting main volumes, subvolumes, and patches."""

    def __init__(self, dataset, total_samples, start_step=0):
        self.dataset = dataset
        self.total_samples = total_samples
        self.main_volumes = dataset.main_volumes
        self.start_step = start_step

    def __iter__(self):
        """Yield patch indices until the requested number of samples is reached."""
        yielded_count = 0
        skipped = 0
        main_vols = self.main_volumes.copy()

        # Restart the volume traversal after all main volumes have been visited.
        while yielded_count < self.total_samples:

            # Randomize the order of main volumes for each traversal.
            random.shuffle(main_vols)

            # Traverse the main volumes in the randomized order.
            for mv in main_vols:

                # Stop once the requested number of samples has been yielded.
                if yielded_count >= self.total_samples:
                    return

                # Randomly select a subvolume belonging to the current main volume.
                sub_dict = self.dataset.main_to_sub[mv]
                subvol = random.choice(list(sub_dict.keys()))

                # Randomly select a patch from the selected subvolume.
                idx = random.choice(sub_dict[subvol])

                # Skip samples corresponding to already completed training steps.
                if skipped < self.start_step:
                    skipped += 1
                    continue

                # Yield the patch index when requested by the DataLoader.
                yield idx

                yielded_count += 1

    def __len__(self):
        return self.total_samples


# =========================================================
# PATCH DATASET (DenseNet + Diffusion ready)
# =========================================================
class PatchDataset(Dataset):
    """
    HDF5 patch dataset supporting DenseNet and diffusion training modes.

    Supported modes:
        dense:
            Interpolated input and full target patch.

        dense_global:
            Interpolated input, full target, and global volume.

        diffusion:
            Full patch rescaled to the [-1, 1] range.

        dense_cord:
            Interpolated input, full target, and normalized coordinates.

        dense_global_cord:
            Interpolated input, full target, global volume, and coordinates.
    """

    def __init__(
        self,
        meta,
        full_dir,
        interp_dir=None,
        global_dir=None,
        mode="dense",  # dense or diffusion or dense_global ort dense_cord or dense_global_cord
        channels="H",
        val_subset_size=None,
    ):
        self.meta = meta
        self.base_meta = meta
        self.channels = channels

        self.full_dir = full_dir
        self.interp_dir = interp_dir

        self.mode = mode
        # Store the requested fixed validation subset size.
        self.val_subset_size = val_subset_size

        self.global_dir = global_dir
        # Load full volume shapes when spatial coordinates are required.
        if self.mode in ["dense_cord", "dense_global_cord"]:

            self.volume_shapes = {}

            for item in self.meta:

                vol_id = item["volume_id"]

                if vol_id not in self.volume_shapes:

                    path = os.path.join(self.full_dir, f"{vol_id}.h5")

                    with h5py.File(path, "r") as f:

                        self.volume_shapes[vol_id] = f["H"].shape

        # Select a fixed validation subset or build the hierarchical
        # main-volume-to-subvolume-to-patch index used for training.
        if val_subset_size is not None:
            rng = random.Random(42)
            self.val_indices = rng.sample(self.meta, val_subset_size)
        else:
            self.val_indices = None
            self.main_to_sub = defaultdict(lambda: defaultdict(list))

            for idx, item in enumerate(self.meta):
                vol_id = item["volume_id"]

                parts = vol_id.split("_subvol_")
                main_vol = parts[0]
                sub_vol = vol_id

                self.main_to_sub[main_vol][sub_vol].append(idx)

            self.main_volumes = list(self.main_to_sub.keys())

    # -----------------------------------------------------
    def __len__(self):
        """Return the number of metadata entries in the dataset."""
        return len(self.meta)

    # -----------------------------------------------------
    def _load_h5_patch(self, path, z, y, x, dz, dy, dx):
        """Load a spatial patch from the requested HDF5 volume."""
        with h5py.File(path, "r", swmr=True, libver="latest") as f:
            # -----------------------------------------
            # CHANNEL HANDLING
            # -----------------------------------------
            if self.channels == "H":
                data = f["H"][z : z + dz, y : y + dy, x : x + dx]

            elif self.channels == "E":
                data = f["E"][z : z + dz, y : y + dy, x : x + dx]

            elif self.channels == "HE":
                h_patch = f["H"][z : z + dz, y : y + dy, x : x + dx]
                e_patch = f["E"][z : z + dz, y : y + dy, x : x + dx]

                data = np.stack([h_patch, e_patch], axis=0)
            else:
                raise ValueError("Unknown channel mode")

        return data

    # -----------------------------------------------------
    def __getitem__(self, idx):
        """Load and prepare one training or validation sample."""

        # Use the fixed subset for validation and the full metadata otherwise.
        if self.val_indices is not None:
            item = self.val_indices[idx]
        else:
            # item = self.meta[0] #train/debug testing !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
            item = self.meta[idx]
        vol_id = item["volume_id"]
        z, y, x = item["start_coord"]
        dz, dy, dx = item["patch_size"]

        full_path = os.path.join(self.full_dir, f"{vol_id}.h5")

        # =================================================
        # INPUT SELECTION
        # =================================================
        if self.mode == "dense":
            # Load the interpolated input and corresponding full-resolution target.
            input_path = os.path.join(
                self.interp_dir, f"{vol_id}_sparse5_interpolated.h5"
            )
            inp = self._load_h5_patch(input_path, z, y, x, dz, dy, dx)

            gt = self._load_h5_patch(full_path, z, y, x, dz, dy, dx)
            # Convert the selected channels to PyTorch tensors.
            if self.channels == "HE":
                inp = torch.from_numpy(inp.astype(np.float32))
                gt = torch.from_numpy(gt.astype(np.float32))
            else:
                inp = torch.from_numpy(inp.astype(np.float32)).unsqueeze(0)
                gt = torch.from_numpy(gt.astype(np.float32)).unsqueeze(0)
            return inp, gt
        elif self.mode == "dense_global":
            # Load the interpolated local input and full-resolution target.
            input_path = os.path.join(
                self.interp_dir, f"{vol_id}_sparse5_interpolated.h5"
            )
            inp = self._load_h5_patch(input_path, z, y, x, dz, dy, dx)

            gt = self._load_h5_patch(full_path, z, y, x, dz, dy, dx)
            global_path = os.path.join(
                self.global_dir, f"{vol_id}_sparse5_downsampled.h5"
            )
            # t0 = time.time()
            with h5py.File(global_path, "r", swmr=True, libver="latest") as f:

                if self.channels == "H":
                    h = f["H"][:]
                    confidence = f["confidence"][:]

                    gVol = np.stack([h, confidence], axis=0)
                elif self.channels == "E":
                    e = f["E"][:]
                    confidence = f["confidence"][:]

                    gVol = np.stack([e, confidence], axis=0)
                elif self.channels == "HE":

                    h = f["H"][:]
                    e = f["E"][:]

                    confidence = f["confidence"][:]

                    gVol = np.stack([h, e, confidence], axis=0)
                # print("gVol load:", time.time() - t0)
            # Convert the local and global arrays to PyTorch tensors.
            if self.channels == "HE":
                inp = torch.from_numpy(inp.astype(np.float32))
                gt = torch.from_numpy(gt.astype(np.float32))
                gVol = torch.from_numpy(gVol.astype(np.float32))
            else:
                inp = torch.from_numpy(inp.astype(np.float32)).unsqueeze(0)
                gt = torch.from_numpy(gt.astype(np.float32)).unsqueeze(0)
                gVol = torch.from_numpy(gVol.astype(np.float32))
            return inp, gt, gVol
        elif self.mode == "diffusion":
            # Load the full patch used as the diffusion input.
            inp = self._load_h5_patch(full_path, z, y, x, dz, dy, dx)
            inp = inp.astype(np.float32)
            # Rescale normalized image intensities from [0, 1] to [-1, 1].
            inp = inp * 2.0 - 1.0
            # Convert the selected channels to PyTorch tensors.
            if self.channels == "HE":
                inp = torch.from_numpy(inp.astype(np.float32))
            else:
                inp = torch.from_numpy(inp.astype(np.float32)).unsqueeze(0)
            return inp
        elif self.mode == "dense_cord":
            # Load the interpolated input and full-resolution target.
            input_path = os.path.join(
                self.interp_dir, f"{vol_id}_sparse5_interpolated.h5"
            )
            inp = self._load_h5_patch(input_path, z, y, x, dz, dy, dx)

            gt = self._load_h5_patch(full_path, z, y, x, dz, dy, dx)
            # Generate normalized voxel coordinates for the current patch.

            Z, Y, X = self.volume_shapes[vol_id]

            z0, y0, x0 = item["start_coord"]

            dz, dy, dx = item["patch_size"]

            z_coord = torch.arange(z0, z0 + dz).float() / (Z - 1)

            y_coord = torch.arange(y0, y0 + dy).float() / (Y - 1)

            x_coord = torch.arange(x0, x0 + dx).float() / (X - 1)

            zz, yy, xx = torch.meshgrid(z_coord, y_coord, x_coord, indexing="ij")

            coord = torch.stack([zz, yy, xx], dim=0)
            # Convert the image data and coordinates to model input tensors.
            if self.channels == "HE":
                inp = torch.from_numpy(inp.astype(np.float32))
                inp = torch.cat([inp, coord], dim=0)
                gt = torch.from_numpy(gt.astype(np.float32))
            else:
                inp = torch.from_numpy(inp.astype(np.float32)).unsqueeze(0)
                inp = torch.cat([inp, coord], dim=0)
                gt = torch.from_numpy(gt.astype(np.float32)).unsqueeze(0)
            return inp, gt
        elif self.mode == "dense_global_cord":
            # Load the interpolated input and full-resolution target.
            input_path = os.path.join(
                self.interp_dir, f"{vol_id}_sparse5_interpolated.h5"
            )
            inp = self._load_h5_patch(input_path, z, y, x, dz, dy, dx)

            gt = self._load_h5_patch(full_path, z, y, x, dz, dy, dx)
            global_path = os.path.join(
                self.global_dir, f"{vol_id}_sparse5_downsampled.h5"
            )
            # t0 = time.time()
            with h5py.File(global_path, "r", swmr=True, libver="latest") as f:

                if self.channels == "H":
                    h = f["H"][:]
                    confidence = f["confidence"][:]

                    gVol = np.stack([h, confidence], axis=0)
                elif self.channels == "E":
                    e = f["E"][:]
                    confidence = f["confidence"][:]

                    gVol = np.stack([e, confidence], axis=0)
                elif self.channels == "HE":

                    h = f["H"][:]
                    e = f["E"][:]

                    confidence = f["confidence"][:]

                    gVol = np.stack([h, e, confidence], axis=0)
                # print("gVol load:", time.time() - t0)
            # Generate normalized voxel coordinates for the current patch.
            Z, Y, X = self.volume_shapes[vol_id]

            z0, y0, x0 = item["start_coord"]

            dz, dy, dx = item["patch_size"]

            z_coord = torch.arange(z0, z0 + dz).float() / (Z - 1)

            y_coord = torch.arange(y0, y0 + dy).float() / (Y - 1)

            x_coord = torch.arange(x0, x0 + dx).float() / (X - 1)

            zz, yy, xx = torch.meshgrid(z_coord, y_coord, x_coord, indexing="ij")

            coord = torch.stack([zz, yy, xx], dim=0)
            # Convert image data, coordinates, and global data to tensors.
            if self.channels == "HE":
                inp = torch.from_numpy(inp.astype(np.float32))
                inp = torch.cat([inp, coord], dim=0)
                gt = torch.from_numpy(gt.astype(np.float32))
                gVol = torch.from_numpy(gVol.astype(np.float32))
            else:
                inp = torch.from_numpy(inp.astype(np.float32)).unsqueeze(0)
                inp = torch.cat([inp, coord], dim=0)
                gt = torch.from_numpy(gt.astype(np.float32)).unsqueeze(0)
                gVol = torch.from_numpy(gVol.astype(np.float32))
            return inp, gt, gVol
        else:
            raise ValueError(f"Unknown mode: {self.mode}")


# =========================================================
# DATA LOADER FACTORY
# =========================================================
def load_and_process_data(
    data_root,
    batch_size=32,
    num_workers=4,
    prefetch_factor=2,
    mode="dense",
    channels="H",
    total_training_steps=150000,
    resume_step=0,
):
    """
    Create training and validation DataLoaders with their datasets.

    Args:
        data_root: Root directory containing train and validation data.
        batch_size: Number of samples per DataLoader batch.
        num_workers: Number of worker processes used for data loading.
        prefetch_factor: Number of batches prefetched by each worker.
        mode: Training mode controlling the returned sample contents.
        channels: H&E channel configuration.
        total_training_steps: Number of training steps represented by the sampler.
        resume_step: Number of already processed samples to skip when resuming.

    Returns:
        Training DataLoader, validation DataLoader, training dataset,
        and validation dataset.
    """
    train_full = os.path.join(data_root, "train/full")
    train_interp = os.path.join(data_root, "train/interpolated")
    if mode in ["dense_global", "dense_global_cord"]:
        train_global = "/media/rishabh/3886cc6f-c5b1-41b9-8e44-b22a71ef2d75/subvolumes/train/downsampled_256"
    else:
        train_global = None

    # Select the patch metadata file for the requested training mode.
    if mode in ["dense", "dense_cord"]:
        train_meta_path = os.path.join(
            data_root, "train", "patch_coordinates_train_128.json"
        )
    elif mode in ["dense_global", "dense_global_cord"]:
        train_meta_path = os.path.join(
            data_root, "train", "patch_coordinates_train_128.json"
        )
    elif mode == "diffusion":
        train_meta_path = os.path.join(
            data_root, "train", "patch_coordinates_train_128.json"
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")
    with open(train_meta_path, "r") as f:
        train_meta = json.load(f)

    # train_meta = train_meta[:10] #debugging only!!!!!!!! #debug
    val_full = os.path.join(data_root, "val/full")
    val_interp = os.path.join(data_root, "val/interpolated")
    if mode in ["dense_global", "dense_global_cord"]:
        val_global = "/media/rishabh/3886cc6f-c5b1-41b9-8e44-b22a71ef2d75/subvolumes/val/downsampled_256"
    else:
        val_global = None

    # Select the corresponding validation patch metadata file.
    if mode in ["dense", "dense_cord"]:
        val_meta_path = os.path.join(data_root, "val", "patch_coordinates_val_128.json")
    elif mode in ["dense_global", "dense_global_cord"]:
        val_meta_path = os.path.join(data_root, "val", "patch_coordinates_val_128.json")
    elif mode == "diffusion":
        val_meta_path = os.path.join(data_root, "val", "patch_coordinates_val_128.json")
    else:
        raise ValueError(f"Unknown mode: {mode}")
    with open(val_meta_path, "r") as f:
        val_meta = json.load(f)

    # Initialize training and fixed-subset validation datasets.
    train_dataset = PatchDataset(
        meta=train_meta,
        full_dir=train_full,
        interp_dir=train_interp,
        global_dir=train_global,
        mode=mode,
        channels=channels,
        val_subset_size=None,
    )

    val_dataset = PatchDataset(
        meta=val_meta,
        full_dir=val_full,
        interp_dir=val_interp,
        global_dir=val_global,
        mode=mode,
        channels=channels,
        val_subset_size=1000,
    )

    print(f"[INFO] Mode: {mode}")
    print(f"[INFO] Train patches: {len(train_dataset)}")
    print(f"[INFO] Val patches:   {len(val_dataset)}")
    total_samples = total_training_steps * batch_size

    # Sample training patches while accounting for resumed training steps.
    train_sampler = IndependentHierarchicalSampler(
        dataset=train_dataset, total_samples=total_samples, start_step=resume_step
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=prefetch_factor,
        drop_last=True,
    )

    # Validation uses the fixed subset without random sampling.
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=prefetch_factor,
    )

    return train_loader, val_loader, train_dataset, val_dataset
