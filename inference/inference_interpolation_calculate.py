"""
3D B-Spline Interpolation Evaluation
------------------------------------
Reconstructs sparse H&E volumes using 3D B-spline interpolation and evaluates
the reconstruction quality using PSNR, SSIM, and HFEN.

Input:
    - HDF5 volumes containing H and E channels.
    - Sparse sampling step along the z-axis.

Output:
    - Per-volume metrics saved as Parquet and CSV.
    - Printed descriptive statistics and aggregated H, E, and mean H&E metrics.

Usage:
    python inference_interpolation_calculate.py

    Optional arguments:
        --full_dir <PATH_TO_INPUT_VOLUMES>
        --out <PATH_TO_OUTPUT_PARQUET>
        --step <SPARSE_SAMPLING_STEP>
        --workers <NUMBER_OF_PROCESSES>
"""

import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy.ndimage import gaussian_laplace
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm

# =========================================================
# METRICS
# =========================================================


def psnr(gt, pred):
    """Calculate the peak signal-to-noise ratio between ground truth and prediction."""
    mse = np.mean((gt - pred) ** 2)

    return 10 * np.log10(gt.max() ** 2 / (mse + 1e-8))


def ssim_3d(gt, pred):
    """
    Calculate the mean slice-wise structural similarity over the z-axis.

    Args:
        gt: Ground-truth volume with shape (Z, Y, X).
        pred: Predicted volume with the same shape as the ground truth.

    Returns:
        Mean SSIM across all z-slices.
    """
    scores = []

    # Calculate 2D SSIM independently for each z-slice.
    for z in range(gt.shape[0]):

        scores.append(ssim(gt[z], pred[z], data_range=1))

    return float(np.mean(scores))


def hfen_3d(gt, pred, sigma=1.5):
    """
    Calculate the high-frequency error norm using a Laplacian-of-Gaussian filter.

    Args:
        gt: Ground-truth volume with shape (Z, Y, X).
        pred: Predicted volume with the same shape as the ground truth.
        sigma: Standard deviation of the Gaussian kernel.

    Returns:
        HFEN value measuring the difference between high-frequency structures.
    """
    # Apply the Laplacian-of-Gaussian filter to emphasize high-frequency structures.
    gt_log = gaussian_laplace(gt, sigma)
    pred_log = gaussian_laplace(pred, sigma)

    return np.linalg.norm(gt_log - pred_log) / (np.linalg.norm(gt_log) + 1e-8)


# =========================================================
# SPLINE INTERPOLATION
# =========================================================


def bspline_reconstruct(volume, step=5):
    """
    Reconstruct a volume from sparsely sampled z-slices using 3D B-spline interpolation.

    Args:
        volume: Input volume with shape (Z, Y, X).
        step: Sampling interval along the z-axis.

    Returns:
        Reconstructed volume with the original input shape and values clipped to [0, 1].
    """
    sparse = volume[::step]

    sparse_img = sitk.GetImageFromArray(sparse)
    sparse_img.SetSpacing((1.0, 1.0, float(step)))

    target_size = [
        volume.shape[2],  # X
        volume.shape[1],  # Y
        volume.shape[0],  # Z
    ]

    reconstruction = sitk.Resample(
        sparse_img,
        target_size,
        sitk.Transform(),
        sitk.sitkBSpline,
        sparse_img.GetOrigin(),
        (1.0, 1.0, 1.0),
        sparse_img.GetDirection(),
        0.0,
        sitk.sitkFloat32,
    )

    # Restrict reconstructed intensities to the normalized range [0, 1].
    return np.clip(sitk.GetArrayFromImage(reconstruction), 0, 1)


# =========================================================
# PROCESS ONE VOLUME
# =========================================================


def process_volume(path, step):
    """
    Load one H&E volume, perform B-spline reconstruction, and calculate metrics.

    Args:
        path: Path to the input HDF5 volume.
        step: Sampling interval used for sparse z-slice reconstruction.

    Returns:
        Dictionary containing the volume identifier and H, E, and mean metrics.
    """
    volume_id = path.stem

    # Load the ground-truth H&E channels from the HDF5 volume.
    with h5py.File(path, "r") as f:

        h = f["H"][:].astype(np.float32)
        e = f["E"][:].astype(np.float32)

    # Reconstruct the H and E channels independently from sparse z-slices.
    pred_h = bspline_reconstruct(h, step)

    pred_e = bspline_reconstruct(e, step)

    # Calculate PSNR, SSIM, and HFEN for the H channel.
    psnr_h = psnr(h, pred_h)
    ssim_h = ssim_3d(h, pred_h)
    hfen_h = hfen_3d(h, pred_h)

    # Calculate PSNR, SSIM, and HFEN for the E channel.
    psnr_e = psnr(e, pred_e)
    ssim_e = ssim_3d(e, pred_e)
    hfen_e = hfen_3d(e, pred_e)

    # Store channel-specific metrics and their H&E averages.
    result = {
        "volume_id": volume_id,
        "psnr_h": psnr_h,
        "ssim_h": ssim_h,
        "hfen_h": hfen_h,
        "psnr_e": psnr_e,
        "ssim_e": ssim_e,
        "hfen_e": hfen_e,
        "psnr_mean": (psnr_h + psnr_e) / 2,
        "ssim_mean": (ssim_h + ssim_e) / 2,
        "hfen_mean": (hfen_h + hfen_e) / 2,
    }

    return result


# =========================================================
# WORKER
# =========================================================


def worker(args):
    """
    Process one volume in a parallel worker.

    Args:
        args: Tuple containing the volume path and sparse sampling step.

    Returns:
        Dictionary containing the evaluation metrics for one volume.
    """
    path, step = args

    return process_volume(path, step)


def print_summary(df):
    """
    Print aggregated evaluation metrics for all processed volumes.

    Args:
        df: DataFrame containing per-volume evaluation metrics.

    Returns:
        None.
    """

    print("\n==============================")
    print(" 3D B-SPLINE INTERPOLATION ")
    print("==============================")

    print("\nH Channel")
    print(f"PSNR : {df['psnr_h'].mean():.2f} ± {df['psnr_h'].std():.2f}")
    print(f"SSIM : {df['ssim_h'].mean():.4f} ± {df['ssim_h'].std():.4f}")
    print(f"HFEN : {df['hfen_h'].mean():.4f} ± {df['hfen_h'].std():.4f}")

    print("\nE Channel")
    print(f"PSNR : {df['psnr_e'].mean():.2f} ± {df['psnr_e'].std():.2f}")
    print(f"SSIM : {df['ssim_e'].mean():.4f} ± {df['ssim_e'].std():.4f}")
    print(f"HFEN : {df['hfen_e'].mean():.4f} ± {df['hfen_e'].std():.4f}")

    print("\nMean (H+E)")
    print(f"PSNR : {df['psnr_mean'].mean():.2f} ± {df['psnr_mean'].std():.2f}")
    print(f"SSIM : {df['ssim_mean'].mean():.4f} ± {df['ssim_mean'].std():.4f}")
    print(f"HFEN : {df['hfen_mean'].mean():.4f} ± {df['hfen_mean'].std():.4f}")


# =========================================================
# MAIN
# =========================================================


def main():
    """Evaluate 3D B-spline reconstructions for all input volumes."""

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--full_dir",
        default="/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/full",
    )

    parser.add_argument(
        "--out",
        default="/home/rishabh/Desktop/3D_sparse_sampling_inpainting/results/results_bspline_3d.parquet",
    )

    parser.add_argument("--step", type=int, default=5)

    parser.add_argument("--workers", type=int, default=4)

    args = parser.parse_args()

    # Find all HDF5 volumes in the input directory.
    volumes = sorted(Path(args.full_dir).glob("*.h5"))

    print(f"Found {len(volumes)} volumes")

    # Create one parallel job for each input volume.
    jobs = [(v, args.step) for v in volumes]

    results = []

    # Process volumes in parallel and collect the evaluation results.
    with ProcessPoolExecutor(max_workers=args.workers) as executor:

        for r in tqdm(executor.map(worker, jobs), total=len(jobs)):

            results.append(r)

    # Convert per-volume results to a DataFrame for saving and analysis.
    df = pd.DataFrame(results)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    # Save the per-volume metrics in both Parquet and CSV format.
    df.to_parquet(args.out, index=False)

    df.to_csv(args.out.replace(".parquet", ".csv"), index=False)

    print(df.describe())
    print_summary(df)


if __name__ == "__main__":

    multiprocessing.set_start_method("spawn", force=True)

    main()
