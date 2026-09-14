"""
INR Reconstruction Evaluation
------------------------------
Evaluates trained INR models on selected H&E volumes using PSNR, SSIM, and HFEN.

Input:
    - JSON file containing selected volume paths.
    - HDF5 volumes containing H and E channels.
    - Trained INR model checkpoints.

Output:
    - Per-volume metrics saved as Parquet and CSV.
    - Aggregate mean and standard deviation saved as JSON.
    - Printed summary of H, E, and mean H&E metrics.

Usage:
    python inference_INR_cal.py --selection <PATH_TO_SELECTION_JSON>

    Optional arguments:
        --weights_dir <PATH_TO_WEIGHTS>
        --output_dir <PATH_TO_OUTPUT>
        --num_workers <NUMBER_OF_PROCESSES>
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_laplace
from skimage.metrics import structural_similarity as ssim
from torch import nn
from tqdm import tqdm

# =========================================================
# METRICS
# =========================================================


def psnr(gt, pred, max_val=1.0):
    """Calculate the peak signal-to-noise ratio between ground truth and prediction."""
    mse = np.mean((gt - pred) ** 2)
    return 10 * np.log10((max_val**2) / (mse + 1e-8))


def ssim_3d(gt, pred):
    """Calculate the mean slice-wise SSIM over the z-axis."""

    scores = []

    # Calculate 2D SSIM independently for each z-slice.
    for z in range(gt.shape[0]):
        scores.append(ssim(gt[z], pred[z], data_range=1))

    return float(np.mean(scores))


def hfen_3d(gt, pred, sigma=1.5):
    """Calculate the high-frequency error norm using a Laplacian-of-Gaussian filter."""

    # Apply the Laplacian-of-Gaussian filter to emphasize high-frequency structures.
    gt_log = gaussian_laplace(gt, sigma=sigma)

    pr_log = gaussian_laplace(pred, sigma=sigma)

    return np.linalg.norm(gt_log - pr_log) / (np.linalg.norm(gt_log) + 1e-8)


# =========================================================
# LOAD VOLUME
# =========================================================


def load_volume(path):
    """Load the H and E channels from an HDF5 volume."""

    with h5py.File(path, "r") as f:

        H = f["H"][:].astype(np.float32)
        E = f["E"][:].astype(np.float32)

    return H, E


# =========================================================
# CREATE COORDINATES
# =========================================================


def create_coordinates(shape):
    """Create normalized 3D coordinates for every voxel in a volume."""

    z_dim, y_dim, x_dim = shape

    # Create a coordinate for every voxel in the volume.
    z, y, x = np.meshgrid(
        np.arange(z_dim), np.arange(y_dim), np.arange(x_dim), indexing="ij"
    )

    coords = np.stack([z.ravel(), y.ravel(), x.ravel()], axis=1).astype(np.float32)

    # Normalize coordinates to the range [0, 1] for INR input.
    coords /= np.array([z_dim - 1, y_dim - 1, x_dim - 1], dtype=np.float32)

    return coords


# =========================================================
# INR RECONSTRUCTION
# =========================================================


@torch.no_grad()
def reconstruct_INR(
    model, coords, shape, device, batch_size=65536, show_progress=False
):
    """Reconstruct a full H&E volume from normalized voxel coordinates."""

    preds = []

    coords = torch.from_numpy(coords)

    # Process coordinates in batches to limit GPU memory usage.
    iterator = range(0, len(coords), batch_size)

    if show_progress:
        iterator = tqdm(iterator, desc="Inference")
    for i in iterator:

        batch = coords[i : i + batch_size]

        batch = batch.to(device)

        out = model(batch)

        preds.append(out.cpu().numpy())

    # Combine all batch predictions and restore the original volume shape.
    pred = np.concatenate(preds, axis=0)

    pred = pred.reshape(shape[0], shape[1], shape[2], 2)

    H_pred = pred[..., 0]
    E_pred = pred[..., 1]

    # Restrict predicted intensities to the normalized range [0, 1].
    H_pred = np.clip(H_pred, 0, 1)

    E_pred = np.clip(E_pred, 0, 1)

    return H_pred, E_pred


"""
Model based on https://github.com/INR4MICCAI/INRTutorial/blob/main/INR_Tutorial.ipynb
"""


class WIRELayer(nn.Module):
    """
    Implicit representation with Gabor nonlinearity.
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
        self.omega_0 = wire_omega  # Frequency of wavelet
        self.scale_0 = wire_sigma  # Width of wavelet
        self.freqs = nn.Linear(in_size, out_size, bias=True)
        self.scale = nn.Linear(in_size, out_size, bias=True)

    def forward(self, x):
        """Apply the Gabor/WIRE nonlinear transformation."""
        omega = self.omega_0 * self.freqs(x)
        scale = self.scale(x) * self.scale_0
        x = torch.cos(omega) * torch.exp(-(scale * scale))
        return x


class INR(torch.nn.Module):
    """Implicit neural representation used for H&E volume reconstruction."""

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
        """Forward normalized voxel coordinates through the INR."""
        for layer in self.layers:
            x = layer(x)
        return x


# =========================================================
# PROCESS VOLUME
# =========================================================
def process_volume(volume_path, args):
    """Load one volume, run INR reconstruction, and calculate evaluation metrics."""
    device = torch.device("cuda:0")

    # Load the ground-truth H&E volume.
    H_gt, E_gt = load_volume(volume_path)

    shape = H_gt.shape

    # Generate normalized coordinates for every voxel.
    coords = create_coordinates(shape)

    volume_id = volume_path.stem

    # Load the volume-specific INR checkpoint.
    weight_path = Path(args.weights_dir) / f"{volume_id}.pth"

    checkpoint = torch.load(weight_path, map_location=device)

    cfg = checkpoint["config"]

    # Recreate the INR architecture from the stored checkpoint configuration.
    model = INR(
        in_size=3,
        out_size=2,
        hidden_size=cfg["hidden_size"],
        num_layers=cfg["num_layers"],
        wire_omega=cfg["omega"],
        wire_sigma=cfg["sigma"],
    ).to(device)

    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    # Reconstruct both H and E channels from the voxel coordinates.
    H_pred, E_pred = reconstruct_INR(model, coords, shape, device)

    metrics = {}

    # Calculate PSNR, SSIM, and HFEN independently for both channels.
    for name, gt, pred in [("H", H_gt, H_pred), ("E", E_gt, E_pred)]:

        metrics[name] = {
            "PSNR": psnr(gt, pred),
            "SSIM": ssim_3d(gt, pred),
            "HFEN": hfen_3d(gt, pred),
        }

    psnr_h = metrics["H"]["PSNR"]
    ssim_h = metrics["H"]["SSIM"]
    hfen_h = metrics["H"]["HFEN"]

    psnr_e = metrics["E"]["PSNR"]
    ssim_e = metrics["E"]["SSIM"]
    hfen_e = metrics["E"]["HFEN"]

    # Calculate the mean metric across the H and E channels.
    psnr_mean = (psnr_h + psnr_e) / 2
    ssim_mean = (ssim_h + ssim_e) / 2
    hfen_mean = (hfen_h + hfen_e) / 2
    del model
    torch.cuda.empty_cache()
    return {
        "volume_id": volume_id,
        "psnr_h": psnr_h,
        "ssim_h": ssim_h,
        "hfen_h": hfen_h,
        "psnr_e": psnr_e,
        "ssim_e": ssim_e,
        "hfen_e": hfen_e,
        "psnr_mean": psnr_mean,
        "ssim_mean": ssim_mean,
        "hfen_mean": hfen_mean,
    }


# =========================================================
# MAIN
# =========================================================


def main():
    """Evaluate INR reconstructions for all selected volumes and save the results."""

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--selection",
        default="/home/rishabh/Desktop/3D_sparse_sampling_inpainting/Data_creation/INR_selected_volumes.json",
    )

    parser.add_argument("--weights_dir", default="../INR_models")

    parser.add_argument(
        "--output_dir",
        default="/home/rishabh/Desktop/3D_sparse_sampling_inpainting/results",
    )

    parser.add_argument("--num_workers", type=int, default=3)

    args = parser.parse_args()

    # Load the list of volumes selected for evaluation.
    with open(args.selection, "r") as f:
        selection = json.load(f)
    volume_paths = [Path(item["path"]) for item in selection["selection"]]
    output_dir = Path(args.output_dir)

    # Process volumes in parallel and collect the per-volume metrics.
    with ProcessPoolExecutor(max_workers=args.num_workers) as executor:
        results = list(
            tqdm(
                executor.map(process_volume, volume_paths, repeat(args)),
                total=len(volume_paths),
            )
        )
    # =====================================================
    # SAVING AND SUMMARY
    # =====================================================
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(results)
    df.to_parquet(output_dir / f"results_INR.parquet", index=False)
    df.to_csv(output_dir / f"results_INR.csv", index=False)

    # Calculate mean and standard deviation across all evaluated volumes.
    summary = {}

    for metric in [
        "psnr_h",
        "psnr_e",
        "psnr_mean",
        "ssim_h",
        "ssim_e",
        "ssim_mean",
        "hfen_h",
        "hfen_e",
        "hfen_mean",
    ]:

        summary[f"{metric}_mean"] = float(df[metric].mean())
        summary[f"{metric}_std"] = float(df[metric].std())

    def print_summary(name):
        """Print the aggregated evaluation metrics for the selected volumes."""

        print(f"\n=== {name} ===")

        print("\nH Channel")
        print(f"PSNR : {summary[f'psnr_h_mean']:.2f} ± {summary[f'psnr_h_std']:.2f}")
        print(f"SSIM : {summary[f'ssim_h_mean']:.4f} ± {summary[f'ssim_h_std']:.4f}")
        print(f"HFEN : {summary[f'hfen_h_mean']:.4f} ± {summary[f'hfen_h_std']:.4f}")

        print("\nE Channel")
        print(f"PSNR : {summary[f'psnr_e_mean']:.2f} ± {summary[f'psnr_e_std']:.2f}")
        print(f"SSIM : {summary[f'ssim_e_mean']:.4f} ± {summary[f'ssim_e_std']:.4f}")
        print(f"HFEN : {summary[f'hfen_e_mean']:.4f} ± {summary[f'hfen_e_std']:.4f}")

        print("\nMean (H+E)")
        print(
            f"PSNR : {summary[f'psnr_mean_mean']:.2f} ± {summary[f'psnr_mean_std']:.2f}"
        )
        print(
            f"SSIM : {summary[f'ssim_mean_mean']:.4f} ± {summary[f'ssim_mean_std']:.4f}"
        )
        print(
            f"HFEN : {summary[f'hfen_mean_mean']:.4f} ± {summary[f'hfen_mean_std']:.4f}"
        )

    # Print the final evaluation summary.
    print_summary("INR")

    # Save the aggregate evaluation metrics to JSON.
    with open(output_dir / "summary_INR.json", "w") as f:
        json.dump(summary, f, indent=4)


if __name__ == "__main__":
    main()

# Example commands:
# CUDA_VISIBLE_DEVICES=0 python inference_INR_cal.py
