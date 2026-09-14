"""
HDF5 patch dataset and hierarchical sampling for DenseNet training of the mousebrain.

Main stages:
1. Organize training patches by their corresponding main volume.
2. Sample patches independently while balancing sampling across volumes.
3. Load input, ground-truth, global-volume, and coordinate data as required.
4. Create training and validation datasets for the selected model mode.
5. Build PyTorch DataLoaders with configurable batching and worker settings.

Input:
    HDF5 full volumes, interpolated volumes, optional global volumes, and
    JSON patch metadata containing volume IDs, patch coordinates, and sizes.

Output:
    Training and validation DataLoaders together with their corresponding
    PatchDataset instances.

Usage:
    Import the data loading function and call:

        train_loader, val_loader, train_dataset, val_dataset = \
            load_and_process_data(
                data_root=<DATA_ROOT>,
                batch_size=<BATCH_SIZE>,
                mode=<MODE>,
            )

    Supported modes:
        dense
        dense_global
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
    """
    Sample training patches independently while cycling through main volumes.

    The sampler randomly shuffles the available main volumes and selects one
    random patch from each volume before starting another cycle.
    """

    def __init__(self, dataset, total_samples):
        self.dataset = dataset
        self.total_samples = total_samples
        self.main_volumes = dataset.main_volumes

    def __iter__(self):
        yielded_count = 0
        main_vols = self.main_volumes.copy()

        # Restart the volume cycle when all main volumes have been visited.
        while yielded_count < self.total_samples:

            # Randomize the order of main volumes for each cycle.
            random.shuffle(main_vols)

            # Iterate through the shuffled main volumes.
            for mv in main_vols:

                # Stop sampling once the requested number of samples is reached.
                if yielded_count >= self.total_samples:
                    return

                # Select a random patch from the current main volume.
                idx = random.choice(self.dataset.main_to_indices[mv])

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
    HDF5 patch dataset supporting local, global, and coordinate-aware modes.

    Modes:
        dense:
            Input is an interpolated patch and target is the corresponding
            full-resolution patch.

        dense_global:
            Input and target are combined with a downsampled global volume.

        dense_cord:
            Input is augmented with normalized spatial coordinates.

        dense_global_cord:
            Input is augmented with normalized spatial coordinates and a
            downsampled global volume.
    """

    def __init__(
        self,
        meta,
        full_dir,
        interp_dir=None,
        global_dir=None,
        mode="dense",  # dense or dense_global ort dense_cord or dense_global_cord
        val_subset_size=None,
    ):
        self.meta = meta
        self.base_meta = meta

        self.full_dir = full_dir
        self.interp_dir = interp_dir

        self.mode = mode

        # Use a fixed validation subset when requested.
        self.val_subset_size = val_subset_size

        self.global_dir = global_dir

        # Store full volume shapes for coordinate normalization.
        if self.mode in ["dense_cord", "dense_global_cord"]:

            self.volume_shapes = {}

            for item in self.meta:

                vol_id = item["volume_id"]

                if vol_id not in self.volume_shapes:

                    path = os.path.join(self.full_dir, f"{vol_id}_normalized.h5")

                    with h5py.File(path, "r") as f:

                        self.volume_shapes[vol_id] = f["image"].shape

        # Select a fixed validation subset or build the training sampling index.
        if val_subset_size is not None:
            rng = random.Random(42)
            self.val_indices = rng.sample(self.meta, val_subset_size)
        else:
            self.val_indices = None
            self.main_to_indices = defaultdict(list)

            for idx, item in enumerate(self.meta):
                main_vol = item["volume_id"]
                self.main_to_indices[main_vol].append(idx)

            self.main_volumes = list(self.main_to_indices.keys())

    # -----------------------------------------------------
    def __len__(self):
        return len(self.meta)

    # -----------------------------------------------------
    def _load_h5_patch(self, path, z, y, x, dz, dy, dx):
        """
        Load a spatial patch from an HDF5 image dataset.

        Args:
            path: Path to the HDF5 file.
            z: Starting Z coordinate.
            y: Starting Y coordinate.
            x: Starting X coordinate.
            dz: Patch size along Z.
            dy: Patch size along Y.
            dx: Patch size along X.

        Returns:
            NumPy array containing the requested image patch.
        """
        with h5py.File(path, "r", swmr=True, libver="latest") as f:

            data = f["image"][z : z + dz, y : y + dy, x : x + dx]

        return data

    # -----------------------------------------------------
    def __getitem__(self, idx):
        """
        Load and prepare one training or validation sample.

        The returned tensors depend on the selected dataset mode and can
        include the interpolated input, ground truth, global volume, and
        normalized spatial coordinates.
        """

        if self.val_indices is not None:
            item = self.val_indices[idx]
        else:
            # item = self.meta[0] #train/debug testing !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
            item = self.meta[idx]

        vol_id = item["volume_id"]
        z, y, x = item["start_coord"]
        dz, dy, dx = item["patch_size"]

        full_path = os.path.join(self.full_dir, f"{vol_id}_normalized.h5")

        # =================================================
        # INPUT SELECTION
        # =================================================
        if self.mode == "dense":

            input_path = os.path.join(
                self.interp_dir, f"{vol_id}_normalized_sparse5_interpolated.h5"
            )

            inp = self._load_h5_patch(input_path, z, y, x, dz, dy, dx)

            gt = self._load_h5_patch(full_path, z, y, x, dz, dy, dx)

            # Convert input and target arrays to PyTorch tensors.
            inp = torch.from_numpy(inp.astype(np.float32)).unsqueeze(0)
            gt = torch.from_numpy(gt.astype(np.float32)).unsqueeze(0)

            return inp, gt

        elif self.mode == "dense_global":

            input_path = os.path.join(
                self.interp_dir, f"{vol_id}_normalized_sparse5_interpolated.h5"
            )

            inp = self._load_h5_patch(input_path, z, y, x, dz, dy, dx)

            gt = self._load_h5_patch(full_path, z, y, x, dz, dy, dx)

            global_path = os.path.join(
                self.global_dir, f"{vol_id}_normalized_downsampled.h5"
            )
            # t0 = time.time()
            with h5py.File(global_path, "r", swmr=True, libver="latest") as f:

                image = f["image"][:]
                confidence = f["confidence"][:]

                gVol = np.stack([image, confidence], axis=0)

            # Convert input, target, and global volume to tensors.
            inp = torch.from_numpy(inp.astype(np.float32)).unsqueeze(0)
            gt = torch.from_numpy(gt.astype(np.float32)).unsqueeze(0)
            gVol = torch.from_numpy(gVol.astype(np.float32))

            return inp, gt, gVol

        elif self.mode == "dense_cord":

            input_path = os.path.join(
                self.interp_dir, f"{vol_id}_normalized_sparse5_interpolated.h5"
            )

            inp = self._load_h5_patch(input_path, z, y, x, dz, dy, dx)

            gt = self._load_h5_patch(full_path, z, y, x, dz, dy, dx)

            # =================================================
            # NORMALIZED COORDINATES
            # =================================================

            Z, Y, X = self.volume_shapes[vol_id]

            z0, y0, x0 = item["start_coord"]

            dz, dy, dx = item["patch_size"]

            z_coord = torch.arange(z0, z0 + dz).float() / (Z - 1)

            y_coord = torch.arange(y0, y0 + dy).float() / (Y - 1)

            x_coord = torch.arange(x0, x0 + dx).float() / (X - 1)

            zz, yy, xx = torch.meshgrid(z_coord, y_coord, x_coord, indexing="ij")

            coord = torch.stack([zz, yy, xx], dim=0)

            # Convert the image and target to tensors and append coordinates.
            inp = torch.from_numpy(inp.astype(np.float32)).unsqueeze(0)
            inp = torch.cat([inp, coord], dim=0)
            gt = torch.from_numpy(gt.astype(np.float32)).unsqueeze(0)

            return inp, gt

        elif self.mode == "dense_global_cord":

            input_path = os.path.join(
                self.interp_dir, f"{vol_id}_normalized_sparse5_interpolated.h5"
            )

            inp = self._load_h5_patch(input_path, z, y, x, dz, dy, dx)

            gt = self._load_h5_patch(full_path, z, y, x, dz, dy, dx)

            global_path = os.path.join(
                self.global_dir, f"{vol_id}_normalized_downsampled.h5"
            )
            # t0 = time.time()
            with h5py.File(global_path, "r", swmr=True, libver="latest") as f:

                image = f["image"][:]
                confidence = f["confidence"][:]

                gVol = np.stack([image, confidence], axis=0)

            # =================================================
            # NORMALIZED COORDINATES
            # =================================================

            Z, Y, X = self.volume_shapes[vol_id]

            z0, y0, x0 = item["start_coord"]

            dz, dy, dx = item["patch_size"]

            z_coord = torch.arange(z0, z0 + dz).float() / (Z - 1)

            y_coord = torch.arange(y0, y0 + dy).float() / (Y - 1)

            x_coord = torch.arange(x0, x0 + dx).float() / (X - 1)

            zz, yy, xx = torch.meshgrid(z_coord, y_coord, x_coord, indexing="ij")

            coord = torch.stack([zz, yy, xx], dim=0)

            # Convert arrays to tensors and append the coordinate channels.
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
    total_training_steps=150000,
):
    """
    Create training and validation DataLoaders for the selected mode.

    Args:
        data_root: Root directory containing the train and validation data.
        batch_size: Number of patches per batch.
        num_workers: Number of DataLoader worker processes.
        prefetch_factor: Number of batches prefetched by each worker.
        mode: Dataset mode controlling the available input information.
        total_training_steps: Number of training steps used to determine the
            total number of sampled training patches.

    Returns:
        Training DataLoader, validation DataLoader, training dataset, and
        validation dataset.
    """
    train_full = os.path.join(data_root, "train/full")
    train_interp = os.path.join(data_root, "train/interpolated")

    # Use external SSD paths for faster training data access.
    train_full = "/media/rishabh/Extreme SSD/XU2024/train/full"
    train_interp = "/media/rishabh/Extreme SSD/XU2024/train/interpolated"

    if mode in ["dense_global", "dense_global_cord"]:
        train_global = "/media/rishabh/3886cc6f-c5b1-41b9-8e44-b22a71ef2d75/mousebrain_downsampled/train/downsampled_256"
    else:
        train_global = None

    train_meta_path = os.path.join(
        data_root, "train", "patch_coordinates_train_128.json"
    )

    # Load patch coordinates and volume IDs for the training set.
    with open(train_meta_path, "r") as f:
        train_meta = json.load(f)

    # train_meta = train_meta[:10] #debugging only!!!!!!!! #debug

    val_full = os.path.join(data_root, "val/full")
    val_interp = os.path.join(data_root, "val/interpolated")

    if mode in ["dense_global", "dense_global_cord"]:
        val_global = "/media/rishabh/3886cc6f-c5b1-41b9-8e44-b22a71ef2d75/mousebrain_downsampled/val/downsampled_256"
    else:
        val_global = None

    val_meta_path = os.path.join(data_root, "val", "patch_coordinates_val_128.json")

    # Load patch coordinates and volume IDs for the validation set.
    with open(val_meta_path, "r") as f:
        val_meta = json.load(f)

    train_dataset = PatchDataset(
        meta=train_meta,
        full_dir=train_full,
        interp_dir=train_interp,
        global_dir=train_global,
        mode=mode,
        val_subset_size=None,
    )

    val_dataset = PatchDataset(
        meta=val_meta,
        full_dir=val_full,
        interp_dir=val_interp,
        global_dir=val_global,
        mode=mode,
        val_subset_size=1000,
    )

    print(f"[INFO] Mode: {mode}")
    print(f"[INFO] Train patches: {len(train_dataset)}")
    print(f"[INFO] Val patches:   {len(val_dataset)}")

    # Sample enough patches to cover the configured number of training steps.
    total_samples = total_training_steps * batch_size

    train_sampler = IndependentHierarchicalSampler(
        dataset=train_dataset, total_samples=total_samples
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
