"""
Train implicit neural representations (INRs) for sparse-slice H&E reconstruction.

Main stages:
    - Load the selected H&E volumes and construct sparse training data.
    - Normalize spatial coordinates to the [0, 1] range.
    - Train a WIRE-based INR on known z-slices.
    - Validate on fixed missing z-slices using L1 loss and PSNR.
    - Save the best model checkpoint for each volume.

Input:
    - JSON file containing the selected volume filenames.
    - Full H&E HDF5 subvolumes containing `H` and `E` datasets.

Output:
    - One `.pth` checkpoint per successfully trained volume.
    - Training and validation metrics logged to Weights & Biases.

Usage:
    CUDA_VISIBLE_DEVICES=0 python train_INR.py
"""

import argparse
import json
import math
import os
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import nn
from tqdm import tqdm

import wandb

# ============================================================
# ARGUMENTS
# ============================================================


def parse_args():
    """Parse command-line arguments for INR training."""

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--selection",
        type=str,
        default="/home/rishabh/Desktop/3D_sparse_sampling_inpainting/Data_creation/INR_selected_volumes.json",
        help="JSON file with selected INR volumes",
    )

    parser.add_argument(
        "--data_dir",
        type=str,
        default="/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/full",
        help="Folder containing full subvolumes",
    )

    parser.add_argument("--step", type=int, default=5, help="Sparse slice spacing")

    parser.add_argument("--output_dir", type=str, default="./INR_models")

    parser.add_argument("--epochs", type=int, default=1000000)

    parser.add_argument("--batch_size", type=int, default=65536)

    return parser.parse_args()


# ============================================================
# LOAD SELECTION
# ============================================================


def load_selection(path):
    """Load the selected volume entries from the JSON file."""

    with open(path, "r") as f:
        data = json.load(f)

    return data["selection"]


# ============================================================
# METRIC
# ============================================================


def psnr(gt, pred, max_val=1.0):
    """Compute peak signal-to-noise ratio between target and prediction."""

    mse = torch.mean((gt - pred) ** 2)
    return 10 * torch.log10((max_val**2) / (mse + 1e-8))


# ============================================================
# CREATE INR TRAINING DATA
# ============================================================


def create_sparse_training_data(volume_path, step, num_val_slices=20):
    """Create coordinate-value pairs for known and held-out z-slices."""

    with h5py.File(volume_path, "r") as f:

        H = f["H"][:]
        E = f["E"][:]

    z_dim, y_dim, x_dim = H.shape

    # -----------------------------
    # Training slices
    # -----------------------------

    # Use regularly spaced z-slices as the sparse training observations.
    train_z = np.arange(0, z_dim, step)

    # -----------------------------
    # Validation slices (fixed)
    # -----------------------------

    # Select reproducible missing slices that are excluded from training.
    missing_z = np.array([z for z in range(z_dim) if z % step != 0])

    rng = np.random.default_rng(42)

    val_z = rng.choice(missing_z, size=num_val_slices, replace=False)

    val_z = np.sort(val_z)

    def create_points(z_indices):

        # Generate voxel coordinates and corresponding H&E values.
        z, y, x = np.meshgrid(
            z_indices, np.arange(y_dim), np.arange(x_dim), indexing="ij"
        )

        coords = np.stack([z.ravel(), y.ravel(), x.ravel()], axis=1)

        values = np.stack([H[z_indices].reshape(-1), E[z_indices].reshape(-1)], axis=1)

        return coords, values

    train_coords, train_values = create_points(train_z)

    val_coords, val_values = create_points(val_z)

    shape = (2, z_dim, y_dim, x_dim)

    print(f"Validation slices: {val_z}")

    return (train_coords, train_values, val_coords, val_values, shape)


# ============================================================
# INR MODEL
# ============================================================


"""
Model based on https://github.com/INR4MICCAI/INRTutorial/blob/main/INR_Tutorial.ipynb
"""


class WIRELayer(nn.Module):
    """
    Implicit representation layer with a Gabor nonlinearity.

    Implementation based on https://github.com/vishwa91/wire
    """

    def __init__(
        self,
        in_size,
        out_size,
        wire_omega: float = 30.0,
        wire_sigma: float = 40.0,
        **kwargs,
    ):
        super().__init__()
        self.omega_0 = wire_omega  # Gabor frequency parameter.
        self.scale_0 = wire_sigma  # Gabor scale parameter.
        self.freqs = nn.Linear(in_size, out_size, bias=True)
        self.scale = nn.Linear(in_size, out_size, bias=True)

    def forward(self, x):
        """Apply the frequency and scale transformations with a Gabor nonlinearity."""

        omega = self.omega_0 * self.freqs(x)
        scale = self.scale(x) * self.scale_0
        x = torch.cos(omega) * torch.exp(-(scale * scale))
        return x


class INR(torch.nn.Module):
    """Coordinate-based implicit neural representation network."""

    def __init__(
        self,
        in_size: int,
        out_size: int,
        hidden_size: int = 256,
        num_layers: int = 5,
        layer_class: nn.Module = WIRELayer,
        **kwargs,
    ):
        super().__init__()

        a = [layer_class(in_size, hidden_size, **kwargs)]
        for i in range(num_layers - 1):
            a.append(layer_class(hidden_size, hidden_size, **kwargs))
        a.append(nn.Linear(hidden_size, out_size))
        self.layers = nn.ModuleList(a)

    def forward(self, x: torch.Tensor):
        """Map normalized spatial coordinates to the predicted H&E values."""

        for layer in self.layers:
            x = layer(x)
        return x


def initialize_wire_weights(network: INR, omega: float):
    """Initialize WIRE layers using frequency-dependent weight ranges."""

    old_weights = network.layers[1].freqs.weight.clone()
    with torch.no_grad():
        # Initialize the first WIRE layer with input-dependent bounds.
        num_input = network.layers[0].freqs.weight.size(-1)
        network.layers[0].freqs.weight.uniform_(-1 / num_input, 1 / num_input)
        network.layers[0].scale.weight.uniform_(-1 / num_input, 1 / num_input)

        # Initialize subsequent WIRE layers according to the frequency parameter.
        for layer in network.layers[1:-1]:
            num_input = layer.freqs.weight.size(-1)
            layer.freqs.weight.uniform_(
                -math.sqrt(6 / num_input) / omega, math.sqrt(6 / num_input) / omega
            )
            layer.scale.weight.uniform_(
                -math.sqrt(6 / num_input) / omega, math.sqrt(6 / num_input) / omega
            )

        # Initialize the final linear reconstruction layer with the same scaling rule.
        num_input = network.layers[-1].weight.size(-1)
        network.layers[-1].weight.uniform_(
            -math.sqrt(6 / num_input) / omega, math.sqrt(6 / num_input) / omega
        )

    # Verify that weights did indeed change.
    new_weights = network.layers[1].freqs.weight
    assert (old_weights - new_weights).abs().sum() > 0.0


# ============================================================
# TRAIN ONE VOLUME
# ============================================================


def train_single_INR(volume_path, output_path, config, device):
    """Train and validate an INR for one H&E volume."""

    wandb.init(
        project="3D_sparse_sampling_inpainting",
        job_type="training_INR",
        name=volume_path.stem,
        config=config,
    )

    print(f"Training INR: {volume_path.name}")

    train_coords, train_values, val_coords, val_values, volume_shape = (
        create_sparse_training_data(volume_path, config["step"])
    )

    # Normalize spatial coordinates independently by the corresponding volume extent.
    norm = np.array(
        [volume_shape[1] - 1, volume_shape[2] - 1, volume_shape[3] - 1],
        dtype=np.float32,
    )

    train_coords = train_coords / norm
    val_coords = val_coords / norm

    # Move training and validation data to the selected device.
    train_coords = torch.from_numpy(train_coords.astype(np.float32)).to(device)

    train_values = torch.from_numpy(train_values.astype(np.float32)).to(device)

    val_coords = torch.from_numpy(val_coords.astype(np.float32)).to(device)

    val_values = torch.from_numpy(val_values.astype(np.float32)).to(device)

    # Initialize the WIRE-based coordinate network.
    model = INR(
        in_size=3,
        out_size=2,
        hidden_size=config["hidden_size"],
        num_layers=config["num_layers"],
        wire_omega=config["omega"],
        wire_sigma=config["sigma"],
    ).to(device)
    initialize_wire_weights(model, config["omega"])

    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=400000, eta_min=5e-6
    )

    loss_fn = (
        torch.nn.L1Loss()
    )  # L1 loss provides a better HFEN score than MSE in this setup.

    n = train_coords.shape[0]
    model.train()
    pbar = tqdm(range(config["epochs"]))
    best_val = float("inf")
    patience = 50
    counter = 0
    for epoch in pbar:

        # Sample a random batch of observed voxels for each optimization step.
        idx = torch.randint(0, n, (config["batch_size"],))
        coords_batch = train_coords[idx]
        values_batch = train_values[idx]

        pred = model(coords_batch)

        loss = loss_fn(pred, values_batch)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        wandb.log(
            {"train/loss": loss.item(), "lr": optimizer.param_groups[0]["lr"]},
            step=epoch,
        )

        pbar.set_postfix(loss=f"{loss.item():.6f}")
        if not torch.isfinite(loss):
            raise RuntimeError(f"Loss became {loss.item()} at epoch {epoch}")

        if epoch > 10000 and epoch <= 410000:
            scheduler.step()
        if epoch % 1000 == 0:

            # Evaluate the current INR on the fixed missing validation slices.
            model.eval()

            with torch.no_grad():

                val_pred = []

                for i in range(0, len(val_coords), config["batch_size"]):

                    pred = model(val_coords[i : i + config["batch_size"]])

                    val_pred.append(pred)

                val_pred = torch.cat(val_pred, dim=0)

                val_loss = loss_fn(val_pred, val_values)
                val_psnr = psnr(val_values, val_pred)

            wandb.log(
                {
                    "val/missing_slice_loss": val_loss.item(),
                    "val/psnr": val_psnr.item(),
                },
                step=epoch,
            )

            print(
                f"Epoch {epoch}: "
                f"train={loss.item():.6f}, "
                f"val={val_loss.item():.6f}, "
                f"PSNR={val_psnr.item():.2f} dB"
            )

            # Save the checkpoint whenever validation loss reaches a new minimum.
            if val_loss.item() < best_val:

                best_val = val_loss.item()
                counter = 0
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "volume": volume_path.name,
                        "step": config["step"],
                        "shape": volume_shape,
                        "config": config,
                    },
                    output_path,
                )

            else:
                counter += 1

            model.train()
            if counter >= patience:
                print("Early stopping")
                break
    wandb.finish()


# ============================================================
# MAIN
# ============================================================


def main():
    """Load the selected volumes and train one INR per volume."""

    args = parse_args()
    config = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": 1e-4,
        "step": args.step,
        "hidden_size": 512,
        "num_layers": 5,
        "omega": 30,
        "sigma": 20,
    }

    device = "cuda" if torch.cuda.is_available() else "cpu"

    selection = load_selection(args.selection)

    data_dir = Path(args.data_dir)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)

    for item in selection:

        filename = item["selected_file"]

        volume_path = data_dir / filename

        output_path = output_dir / f"{filename.replace('.h5','.pth')}"
        # Create a lock file so concurrent processes do not train the same volume.
        lock_path = output_path.with_suffix(".lock")

        if output_path.exists():
            print(f"Skipping {filename} (already finished)")
            continue

        # Acquire an exclusive lock before starting training for this volume.
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
        except FileExistsError:
            print(f"Skipping {filename} (currently processed by another process)")
            continue

        try:
            train_single_INR(volume_path, output_path, config, device)
        finally:
            if lock_path.exists():
                lock_path.unlink()


if __name__ == "__main__":
    main()

# Run with:
# CUDA_VISIBLE_DEVICES=0 python train_INR.py
