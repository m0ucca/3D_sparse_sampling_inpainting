import os
import h5py
import numpy as np
import torch
import random
import json
from torch.utils.data import Dataset, DataLoader, Sampler 
import time



# =========================================================
# PATCH DATASET (DenseNet + Diffusion ready)
# =========================================================
class PatchDataset(Dataset):
    """
    Training:- randomly samples 128^3 patches 
                - excludes the fixed validation region

    Returns:degraded_patch : (C, Z, Y, X) 
            global_volume : (C_global, Zg, Yg, Xg) 
            global_z_start : scalar
    """

    def __init__(
        self,
        degraded_path,
        mode="dense_global", # dense or diffusion or dense_global ort dense_cord or dense_global_cord
        channels="HE",
        patch_size=128,
        total_train_samples=10000 # Defines the length of one training "epoch"
    ):
        self.degraded_path = degraded_path
        self.channels = channels
        self.mode = mode
        self.patch_size = patch_size
        self.total_train_samples = total_train_samples
        #Get dimensions of the original volume and load into RAM
        with h5py.File(self.degraded_path, "r") as f:
            self.vol_shape = f["H"].shape
            print("[INFO] Loading entire volume into RAM. Please wait...")
            if self.channels == "H":
                vol_np = f["H"][:]
            elif self.channels == "E":
                vol_np = f["E"][:]
            elif self.channels == "HE":
                vol_np = np.stack([f["H"][:], f["E"][:]], axis=0)
            # Convert to torch.Tensor immediately to utilize PyTorch's shared memory
            # This prevents RAM duplication when using num_workers > 0
            self.volume_data = torch.from_numpy(vol_np.astype(np.float32))
        self.Z, self.Y, self.X = self.vol_shape
        if self.Z < self.patch_size or self.Y < self.patch_size or self.X < self.patch_size:
            raise ValueError(f"Volume too small for patch size {self.patch_size}.")
        # Define the coordinates for the fixed Validation Cube
        self.val_z = self.Z - self.patch_size
        self.val_y = self.Y - self.patch_size*3
        self.val_x = self.X - self.patch_size*3

        # Load Global Volume only if the mode requires it
        if "global" in self.mode:
            base_name, ext = os.path.splitext(self.degraded_path)
            self.global_path = f"{base_name}_downsampled{ext}"
            
            # Load the global volume into RAM once to prevent I/O bottleneck
            with h5py.File(self.global_path, "r") as f:
                if self.channels == "H":
                    gVol_np = np.stack([f["H"][:], f["confidence"][:]], axis=0)
                elif self.channels == "E":
                    gVol_np = np.stack([f["E"][:], f["confidence"][:]], axis=0)
                elif self.channels == "HE":
                    gVol_np = np.stack([f["H"][:], f["E"][:], f["confidence"][:]], axis=0)
                
                # Save directly as a PyTorch tensor
                self.gVol = torch.from_numpy(gVol_np.astype(np.float32))
        else:
            self.gVol = None
    # -----------------------------------------------------
    def _overlaps_with_val(self, z, y, x):
            """ Checks if a given patch overlaps spatially with the validation cube. """
            p = self.patch_size
            overlap_z = (z < self.val_z + p) and (z + p > self.val_z)
            overlap_y = (y < self.val_y + p) and (y + p > self.val_y)
            overlap_x = (x < self.val_x + p) and (x + p > self.val_x)
            
            return overlap_z and overlap_y and overlap_x
    # -----------------------------------------------------
    def __len__(self):
        if self.mode == "train" or "dense" in self.mode:
            # We use the dataset length for training
            # (In validation dataloader, this method is overridden dynamically or we handle it via factory)
            pass 
        return self.total_train_samples

    # -----------------------------------------------------
    def __getitem__(self, idx):
        p = self.patch_size
        if getattr(self, "is_val", False):
            # Validation mode: always return the fixed validation cube coordinates
            z, y, x = self.val_z, self.val_y, self.val_x
        else:
            # Rejection sampling: keep drawing random coordinates until we find one 
            # that does NOT overlap with the validation cube
            while True:
                z = random.randint(0, self.Z - p)
                y = random.randint(0, self.Y - p)
                x = random.randint(0, self.X - p)
                
                if not self._overlaps_with_val(z, y, x):
                    break # Valid training patch found!
        # Read the patch from the H5 file in the ram 
        if self.channels in ["H", "E"]:
            # Shape is (Z, Y, X), we add channel dim with unsqueeze
            inp = self.volume_data[z:z+p, y:y+p, x:x+p].clone().unsqueeze(0)
        else:
            # Shape is (C, Z, Y, X)
            inp = self.volume_data[:, z:z+p, y:y+p, x:x+p].clone()
        # =================================================
        # MODE SPECIFIC LOGIC (Coordinates & Global Volume)
        # =================================================
        if "cord" in self.mode:
                    # Generate normalized coordinates [0, 1] for the current patch
                    z_coord = torch.arange(z, z+p).float() / (self.Z - 1)
                    y_coord = torch.arange(y, y+p).float() / (self.Y - 1)
                    x_coord = torch.arange(x, x+p).float() / (self.X - 1)

                    zz, yy, xx = torch.meshgrid(z_coord, y_coord, x_coord, indexing="ij")
                    
                    coord = torch.stack([zz, yy, xx], dim=0)
                    
                    # Concatenate coordinates to the input tensor (C+3 channels)
                    inp = torch.cat([inp, coord], dim=0)
        if "global" in self.mode:
            # returns: degraded_input, gVol, global_z_start
            return inp, self.gVol, z
        else:
            # returns: degraded_input, global_z_start
            return inp, z


# =========================================================
# DATA LOADER FACTORY
# =========================================================
def load_and_process_data(
    data_root,
    batch_size=1,
    num_workers=4,
    prefetch_factor=2,
    mode="dense_global",    # dense, dense_cord, dense_global, dense_global_cord
    channels="HE",
    total_training_steps=150000,
    resume_step=0,
):
    """
    Returns train/val dataloaders.
    """
    print(f"[INFO] Initializing Dataloaders with Mode: {mode}")
    train_dataset = PatchDataset(
        degraded_path=data_root,
        mode=mode,
        channels=channels,
        patch_size=128,
        total_train_samples=total_training_steps * batch_size 
    )
    train_dataset.is_val = False

    val_dataset = PatchDataset(
        degraded_path=data_root,
        mode=mode,
        channels=channels,
        patch_size=128,
        total_train_samples=1 # Only 1 validation step needed for the 1 cube
    )
    val_dataset.is_val = True

    print(f"[INFO] Train Dataset Length: {len(train_dataset)} patches")
    print(f"[INFO] Val Dataset Length:   {len(val_dataset)} fixed patch(es)")

    # Initialize DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True, 
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=prefetch_factor,
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size, # Will be 1
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=prefetch_factor
    )

    return train_loader, val_loader, train_dataset, val_dataset