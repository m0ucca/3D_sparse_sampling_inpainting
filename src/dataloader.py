import os
import h5py
import numpy as np
import torch
import random
import json

from torch.utils.data import Dataset, DataLoader


# =========================================================
# PATCH DATASET (DenseNet + Diffusion ready)
# =========================================================
class PatchDataset(Dataset):
    """
    H5 patch dataset with multiple modes:

    MODE = "dense"
        input  = interpolated patch
        target = full patch

    MODE = "diffusion"
        input  = patch 
    """

    def __init__(
        self,
        meta,
        full_dir,
        interp_dir=None,
        mode="dense", # dense or diffusion
        channels="H",
        val_subset_size=None
    ):
        self.meta = meta
        self.base_meta = meta
        self.channels = channels

        self.full_dir = full_dir
        self.interp_dir = interp_dir

        self.mode = mode

        #fixed validation subset
        self.val_subset_size = val_subset_size

        if val_subset_size is not None:
            rng = random.Random(42)
            self.val_indices = rng.sample(self.meta, val_subset_size)
        else:
            self.val_indices = None


    # -----------------------------------------------------
    def __len__(self):
        return len(self.meta)

    # -----------------------------------------------------
    def _load_h5_patch(self, path, x, y, z, dx, dy, dz):
        with h5py.File(path, "r") as f:
            # -----------------------------------------
            # CHANNEL HANDLING
            # -----------------------------------------
            if self.channels == "H":
                data = f["H"][x:x+dx, y:y+dy, z:z+dz]
            elif self.channels == "E":
                data = f["E"][x:x+dx, y:y+dy, z:z+dz]
            elif self.channels == "HE":
                h_patch = f["H"][x:x+dx, y:y+dy, z:z+dz]
                e_patch = f["E"][x:x+dx, y:y+dy, z:z+dz]

                data = np.stack([h_patch, e_patch], axis=0) 
            else:
                raise ValueError("Unknown channel mode")

        return data

    # -----------------------------------------------------
    def __getitem__(self, idx):

        if self.val_indices is not None:
            item = self.val_indices[idx]
        else:
            #item = random.choice(self.meta)
            item = self.meta[0] #train testing !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

        vol_id = item["volume_id"]
        x, y, z = item["start_coord"]
        dx, dy, dz = item["patch_size"]

        full_path = os.path.join(self.full_dir, f"{vol_id}.h5")

        # =================================================
        # INPUT SELECTION
        # =================================================
        if self.mode == "dense":
            input_path = os.path.join(self.interp_dir, f"{vol_id}.h5")
            inp = self._load_h5_patch(input_path, x, y, z, dx, dy, dz)
            gt = self._load_h5_patch(full_path, x, y, z, dx, dy, dz)
            # CONVERT TO TENSOR
            inp = torch.from_numpy(inp.astype(np.float16)).unsqueeze(0)
            gt  = torch.from_numpy(gt.astype(np.float16)).unsqueeze(0)
            return inp, gt
        elif self.mode == "diffusion":
                inp = self._load_h5_patch(full_path, x, y, z, dx, dy, dz)
                inp = inp.astype(np.float32)
                #RESCALE TO [-1,1]
                inp = inp * 2.0 - 1.0
                # CONVERT TO TENSOR
                inp = torch.from_numpy(inp).unsqueeze(0)
                return inp
        else:
            raise ValueError(f"Unknown mode: {self.mode}")



# =========================================================
# DATA LOADER FACTORY
# =========================================================
def load_and_process_data(
    data_root,
    batch_size=32,
    num_workers=15,
    mode="dense",
    channels="H"
):
    """
    Returns train/val dataloaders.
    """
    train_full = os.path.join(data_root, "train/full")
    train_interp = os.path.join(data_root, "train/interpolated")
    if mode == "dense":
        train_meta_path = os.path.join(data_root, "train", "patch_coordinates_train_128.json")
    elif mode == "diffusion":
        train_meta_path = os.path.join(data_root, "train", "patch_coordinates_train_64.json")
    else:
        raise ValueError(f"Unknown mode: {mode}")
    with open(train_meta_path, "r") as f:
        train_meta = json.load(f)


    val_full = os.path.join(data_root, "val/full")
    val_interp = os.path.join(data_root, "val/interpolated")
    if mode == "dense":
        val_meta_path = os.path.join(data_root, "val", "patch_coordinates_val_128.json")
    elif mode == "diffusion":
        val_meta_path = os.path.join(data_root, "val", "patch_coordinates_val_64.json")
    else:
        raise ValueError(f"Unknown mode: {mode}")
    with open(val_meta_path, "r") as f:
        val_meta = json.load(f)
    train_dataset = PatchDataset(
        meta=train_meta,
        full_dir=train_full,
        interp_dir=train_interp,
        mode=mode,
        channels=channels,
        val_subset_size=None
    )

    val_dataset = PatchDataset(
        meta=val_meta,
        full_dir=val_full,
        interp_dir=val_interp,
        mode=mode,
        channels=channels,
        val_subset_size=1000
    )

    print(f"[INFO] Mode: {mode}")
    print(f"[INFO] Train patches: {len(train_dataset)}")
    print(f"[INFO] Val patches:   {len(val_dataset)}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True,
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True
    )

    return train_loader, val_loader, train_dataset, val_dataset