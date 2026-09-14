"""
B-Spline Interpolation Evaluation of a singel volume
---------------------------------
Reconstructs an H&E volume from sparsely sampled z-slices using 3D B-spline
interpolation and evaluates the reconstruction using PSNR, SSIM, and HFEN.

Input:
    - HDF5 volume containing H and E channels.
    - Sparse sampling step along the z-axis.
    - Ground-truth H&E volume for metric evaluation.

Output:
    - Printed PSNR, SSIM, and HFEN values for H, E, and mean H&E channels.

Usage:
    python inference_interpolation_single_volume.py
"""

from pathlib import Path

import h5py
import numpy as np
import SimpleITK as sitk
from scipy.ndimage import gaussian_laplace
from skimage.metrics import structural_similarity as ssim

# =========================================================
# EVALUATION METRICS
# =========================================================


def compute_psnr(gt, pred):
    """Calculate the peak signal-to-noise ratio between ground truth and prediction."""
    mse = np.mean((gt - pred) ** 2)
    return 10 * np.log10(gt.max() ** 2 / (mse + 1e-8))


def compute_ssim_3d(gt, pred):
    """
    Calculate the mean slice-wise structural similarity over the z-axis.

    Args:
        gt: Ground-truth volume with shape (Z, Y, X).
        pred: Predicted volume with the same shape as the ground truth.

    Returns:
        Mean SSIM across all z-slices.
    """
    scores = [ssim(gt[z], pred[z], data_range=1.0) for z in range(gt.shape[0])]
    return float(np.mean(scores))


def compute_hfen_3d(gt, pred, sigma=1.5):
    """
    Calculate the high-frequency error norm using a Laplacian-of-Gaussian filter.

    Args:
        gt: Ground-truth volume with shape (Z, Y, X).
        pred: Predicted volume with the same shape as the ground truth.
        sigma: Standard deviation of the Gaussian kernel.

    Returns:
        HFEN value measuring the difference between high-frequency structures.
    """
    gt_log = gaussian_laplace(gt, sigma=sigma)
    pred_log = gaussian_laplace(pred, sigma=sigma)
    return np.linalg.norm(gt_log - pred_log) / (np.linalg.norm(gt_log) + 1e-8)


# =========================================================
# B-SPLINE INTERPOLATION
# =========================================================


def bspline_reconstruct(volume, step=5):
    """
    Reconstruct a 3D volume from sparsely sampled z-slices using B-spline interpolation.

    Args:
        volume: Input volume with shape (Z, Y, X).
        step: Sampling interval along the z-axis.

    Returns:
        Reconstructed volume with the original shape and values clipped to [0, 1].
    """
    # Subsample along the z-axis to create the sparse volume.
    sparse = volume[::step]

    # Set the physical z-spacing to account for the sparse sampling interval.
    sparse_img = sitk.GetImageFromArray(sparse)
    sparse_img.SetSpacing((1.0, 1.0, float(step)))

    # Define the target dimensions in SimpleITK order: X, Y, Z.
    target_size = [
        volume.shape[2],  # X
        volume.shape[1],  # Y
        volume.shape[0],  # Z
    ]

    # Resample the sparse volume back to the original resolution using B-spline interpolation.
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
    return np.clip(sitk.GetArrayFromImage(reconstruction), 0.0, 1.0)


# =========================================================
# MAIN EVALUATION PIPELINE
# =========================================================


def process_single_volume(file_path, step=5):
    """
    Reconstruct one H&E volume and calculate evaluation metrics.

    Args:
        file_path: Path to the input HDF5 volume.
        step: Sampling interval used for z-axis reconstruction.

    Returns:
        None. Evaluation metrics are printed to the console.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    print(f"Loading volume: {path.name}")
    print(f"Subsampling step factor: {step}")

    # Load the H&E channels from the input volume.
    with h5py.File(path, "r") as f:
        h_gt = f["H"][:].astype(np.float32)
        e_gt = f["E"][:].astype(np.float32)

    # Reconstruct the H&E channels independently using B-spline interpolation.
    print("Reconstructing H channel...")
    h_pred = bspline_reconstruct(h_gt, step=step)

    print("Reconstructing E channel...")
    e_pred = bspline_reconstruct(e_gt, step=step)

    print("load real gt")
    with h5py.File(
        "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/full/c002_B_subvol_006.h5"
    ) as f:
        h_gt = f["H"][:].astype(np.float32)
        e_gt = f["E"][:].astype(np.float32)

    # Calculate PSNR, SSIM, and HFEN for the H channel.
    psnr_h = compute_psnr(h_gt, h_pred)
    ssim_h = compute_ssim_3d(h_gt, h_pred)
    hfen_h = compute_hfen_3d(h_gt, h_pred)

    # Calculate PSNR, SSIM, and HFEN for the E channel.
    psnr_e = compute_psnr(e_gt, e_pred)
    ssim_e = compute_ssim_3d(e_gt, e_pred)
    hfen_e = compute_hfen_3d(e_gt, e_pred)

    # Display the evaluation results for all channels.
    print("\n" + "=" * 45)
    print(f" RESULTS: {path.name}")
    print("=" * 45)

    print("\n--- Hematoxylin (H) ---")
    print(f"PSNR : {psnr_h:.14f} dB")
    print(f"SSIM : {ssim_h:.16f}")
    print(f"HFEN : {hfen_h:.16f}")

    print("\n--- Eosin (E) ---")
    print(f"PSNR : {psnr_e:.14f} dB")
    print(f"SSIM : {ssim_e:.16f}")
    print(f"HFEN : {hfen_e:.16f}")

    print("\n--- Mean (H + E) ---")
    print(f"PSNR : {(psnr_h + psnr_e) / 2:.14f} dB")
    print(f"SSIM : {(ssim_h + ssim_e) / 2:.16f}")
    print(f"HFEN : {(hfen_h + hfen_e) / 2:.16f}")
    print("=" * 45 + "\n")


if __name__ == "__main__":
    # Define the input volume and sparse sampling interval for evaluation.
    FILE_PATH = "/home/rishabh/Desktop/future_work_data/only_degradation/c002_B_subvol_006_simulation_results_no_sparse.h5"
    STEP_SIZE = 5

    process_single_volume(FILE_PATH, step=STEP_SIZE)
