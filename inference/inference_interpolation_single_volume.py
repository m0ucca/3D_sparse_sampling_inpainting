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
    """Calculate Peak Signal-to-Noise Ratio (PSNR)."""
    mse = np.mean((gt - pred) ** 2)
    return 10 * np.log10(gt.max() ** 2 / (mse + 1e-8))


def compute_ssim_3d(gt, pred):
    """Calculate mean 2D SSIM slice-by-slice along the Z-axis."""
    scores = [
        ssim(gt[z], pred[z], data_range=1.0)
        for z in range(gt.shape[0])
    ]
    return float(np.mean(scores))


def compute_hfen_3d(gt, pred, sigma=1.5):
    """Calculate High-Frequency Error Norm (HFEN)."""
    gt_log = gaussian_laplace(gt, sigma=sigma)
    pred_log = gaussian_laplace(pred, sigma=sigma)
    return np.linalg.norm(gt_log - pred_log) / (np.linalg.norm(gt_log) + 1e-8)


# =========================================================
# B-SPLINE INTERPOLATION
# =========================================================

def bspline_reconstruct(volume, step=5):
    """
    Subsamples a 3D volume along the Z-axis by taking every 'step'-th slice,
    then reconstructs it back to full Z-resolution using 3D B-spline interpolation.
    """
    # 1. Subsample along the Z-axis to create a sparse volume
    sparse = volume[::step]

    # 2. Convert numpy array to SimpleITK Image and adjust physical Z-spacing
    sparse_img = sitk.GetImageFromArray(sparse)
    sparse_img.SetSpacing((1.0, 1.0, float(step)))

    # 3. Define the full ground-truth dimensions [X, Y, Z]
    target_size = [
        volume.shape[2],  # X
        volume.shape[1],  # Y
        volume.shape[0],  # Z
    ]

    # 4. Resample back to original grid size using B-Spline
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

    # Convert back to numpy array and ensure values stay in valid range [0, 1]
    return np.clip(sitk.GetArrayFromImage(reconstruction), 0.0, 1.0)


# =========================================================
# MAIN EVALUATION PIPELINE
# =========================================================

def process_single_volume(file_path, step=5):
    """
    Loads one volume file, reconstructs H & E channels, and computes metrics.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    print(f"Loading volume: {path.name}")
    print(f"Subsampling step factor: {step}")

    # Load Ground Truth (GT) H & E channels from HDF5
    with h5py.File(path, "r") as f:
        h_gt = f["H"][:].astype(np.float32)
        e_gt = f["E"][:].astype(np.float32)

    # Reconstruct H & E channels using B-Spline interpolation
    print("Reconstructing H channel...")
    h_pred = bspline_reconstruct(h_gt, step=step)

    print("Reconstructing E channel...")
    e_pred = bspline_reconstruct(e_gt, step=step)
    print("load real gt")
    with h5py.File("/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/full/c002_B_subvol_006.h5") as f:
        h_gt = f["H"][:].astype(np.float32)
        e_gt = f["E"][:].astype(np.float32)
    # Compute metrics for H Channel
    psnr_h = compute_psnr(h_gt, h_pred)
    ssim_h = compute_ssim_3d(h_gt, h_pred)
    hfen_h = compute_hfen_3d(h_gt, h_pred)

    # Compute metrics for E Channel
    psnr_e = compute_psnr(e_gt, e_pred)
    ssim_e = compute_ssim_3d(e_gt, e_pred)
    hfen_e = compute_hfen_3d(e_gt, e_pred)

    # Display Results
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
    # Specify the path to your volume and the desired step size
    FILE_PATH = "/home/rishabh/Desktop/future_work_data/only_degradation/c002_B_subvol_006_simulation_results_no_sparse.h5"
    STEP_SIZE = 5

    process_single_volume(FILE_PATH, step=STEP_SIZE)