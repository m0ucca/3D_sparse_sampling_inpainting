"""
Shape-Based Interpolation (SBI) and Shape-Based Averaging (SBA)
---------------------------------------------------------------
Reconstructs sparsely sampled H&E volumes using shape-based interpolation
and evaluates the reconstruction quality using PSNR, SSIM, and HFEN.

Reference:
    Grevera, G. J., & Udupa, J. K. (1996).
    Shape-Based Interpolation of Multidimensional Grey-Level Images.
    IEEE Transactions on Medical Imaging, 15(6), 881–892.

Input:
    - JSON file containing selected H&E volume paths.
    - HDF5 volumes containing H and E channels.
    - Sparse sampling interval along the z-axis.

Output:
    - Per-volume metrics saved as Parquet and CSV.
    - Aggregate mean and standard deviation saved as JSON.
    - Printed summary of H, E, and mean H&E metrics.

Usage:
    python inference_interpolation_shapebased_cal.py

    Optional arguments:
        --selection <PATH_TO_SELECTION_JSON>
        --step <SPARSE_SAMPLING_STEP>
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
from scipy.ndimage import distance_transform_edt, gaussian_laplace
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm

# =========================================================
# SHAPE-BASED INTERPOLATION
# =========================================================


def quantize_slice(slice_float: np.ndarray) -> np.ndarray:
    """
    Convert a normalized grayscale slice from float32 to uint8.

    Args:
        slice_float: Input 2D slice with values in the range [0, 1].

    Returns:
        Quantized 2D slice with dtype uint8 and values in the range [0, 255].
    """
    clipped = np.clip(slice_float, 0.0, 1.0)
    return np.round(clipped * 255.0).astype(np.uint8)


def lift_slice(slice_uint8: np.ndarray, num_levels: int = 256) -> np.ndarray:
    """
    Lift a grayscale slice into a binary volume along the gray-level axis.

    Args:
        slice_uint8: Input 2D slice with shape (H, W) and dtype uint8.
        num_levels: Number of discrete gray levels used for lifting.

    Returns:
        3D boolean array with shape (num_levels, H, W).
    """
    levels = np.arange(num_levels, dtype=np.uint16)[:, None, None]
    return levels < slice_uint8[None, :, :]


def compute_signed_distance(lifted_binary: np.ndarray) -> np.ndarray:
    """
    Compute the signed distance transform of a lifted binary volume.

    Args:
        lifted_binary: 3D boolean volume with shape (num_levels, H, W).

    Returns:
        3D float32 signed distance field with the same shape as the input.
    """
    # Calculate distances inside the foreground and outside the foreground.
    inside = distance_transform_edt(lifted_binary).astype(np.float32)
    outside = distance_transform_edt(~lifted_binary).astype(np.float32)

    return inside - outside


def interpolate_distance_fields(
    sdt0: np.ndarray, sdt1: np.ndarray, alpha: float
) -> np.ndarray:
    """
    Linearly interpolate two signed distance fields.

    Args:
        sdt0: Signed distance field of the first known slice.
        sdt1: Signed distance field of the second known slice.
        alpha: Interpolation weight between 0.0 and 1.0.

    Returns:
        Interpolated signed distance field with the same shape as the inputs.
    """
    return (1.0 - alpha) * sdt0 + alpha * sdt1


def threshold_distance_field(
    sdt_interp: np.ndarray, zero_is_fg: bool = False
) -> np.ndarray:
    """
    Convert an interpolated signed distance field into a binary volume.

    Args:
        sdt_interp: Interpolated signed distance field.
        zero_is_fg: Whether zero-valued distances are treated as foreground.

    Returns:
        3D boolean volume obtained by thresholding the distance field.
    """
    if zero_is_fg:
        return sdt_interp >= 0.0
    return sdt_interp > 0.0


def collapse_lifted(lifted_binary: np.ndarray) -> np.ndarray:
    """
    Collapse a lifted binary volume back into a grayscale image.

    Args:
        lifted_binary: 3D boolean volume with shape (num_levels, H, W).

    Returns:
        2D uint8 grayscale slice with shape (H, W).
    """
    return np.sum(lifted_binary, axis=0).astype(np.uint8)


def reconstruct_slice_sba(
    sdt0: np.ndarray, sdt1: np.ndarray, alpha: float
) -> np.ndarray:
    """
    Reconstruct one slice using Shape-Based Averaging.

    Args:
        sdt0: Signed distance field of the first known slice.
        sdt1: Signed distance field of the second known slice.
        alpha: Interpolation weight between 0.0 and 1.0.

    Returns:
        Reconstructed 2D float32 slice normalized to the range [0, 1].
    """
    sdt_interp = interpolate_distance_fields(sdt0, sdt1, alpha)

    # Compute the SB0 variant, where zero is treated as background.
    bin_sb0 = threshold_distance_field(sdt_interp, zero_is_fg=False)
    gray_sb0 = collapse_lifted(bin_sb0).astype(np.float32)

    # Compute the SB1 variant, where zero is treated as foreground.
    bin_sb1 = threshold_distance_field(sdt_interp, zero_is_fg=True)
    gray_sb1 = collapse_lifted(bin_sb1).astype(np.float32)

    # Average the two shape-based reconstructions.
    sba_gray = (gray_sb0 + gray_sb1) / 2.0

    # Map the uint8 gray-level range [0, 255] back to [0, 1].
    return sba_gray / 255.0


def interpolate_between_slices(
    slice_start: np.ndarray, slice_end: np.ndarray, num_intermediate: int
):
    """
    Interpolate missing slices between two known slices.

    Args:
        slice_start: First known 2D slice.
        slice_end: Second known 2D slice.
        num_intermediate: Number of intermediate slices to reconstruct.

    Returns:
        Stack of reconstructed slices with shape (num_intermediate, H, W).
    """
    print(f"computing first distance transform", flush=True)
    sdt_start = compute_signed_distance(lift_slice(quantize_slice(slice_start)))

    sdt_end = compute_signed_distance(lift_slice(quantize_slice(slice_end)))

    interpolated = []

    # Reconstruct each intermediate slice using its relative position.
    for i in range(1, num_intermediate + 1):

        alpha = i / (num_intermediate + 1)

        new_slice = reconstruct_slice_sba(sdt_start, sdt_end, alpha)

        interpolated.append(new_slice)

    return np.stack(interpolated, axis=0)


def reconstruct_volume(volume, stride=5):
    """
    Reconstruct a volume from sparsely sampled z-slices.

    Args:
        volume: Input H&E channel with shape (Z, H, W).
        stride: Sampling interval between known z-slices.

    Returns:
        Reconstructed volume with the same shape as the input.
    """
    D, H, W = volume.shape

    output = np.zeros_like(volume)

    known_indices = list(range(0, D, stride))

    # Preserve the original known slices at their physical z-positions.
    for z in known_indices:
        output[z] = volume[z]

    # Compute the signed distance field for the first known slice.
    z0 = known_indices[0]

    sdt_start = compute_signed_distance(lift_slice(quantize_slice(volume[z0])))

    for idx in tqdm(range(len(known_indices) - 1), desc="Reconstructing volume"):

        z0 = known_indices[idx]
        z1 = known_indices[idx + 1]

        # Compute the signed distance field for the next known slice once.
        sdt_end = compute_signed_distance(lift_slice(quantize_slice(volume[z1])))

        # Reconstruct the missing slices between the two known slices.
        for i in range(1, stride):

            alpha = i / stride

            output[z0 + i] = reconstruct_slice_sba(sdt_start, sdt_end, alpha)

        # Reuse the current end field as the start field for the next interval.
        sdt_start = sdt_end

    return output


# =========================================================
# METRICS
# =========================================================


def psnr(gt, pred):
    """Calculate the peak signal-to-noise ratio between ground truth and prediction."""
    mse = np.mean((gt - pred) ** 2)

    return 10 * np.log10(1**2 / (mse + 1e-8))


def ssim_3d(gt, pred):
    """
    Calculate the mean slice-wise structural similarity over the z-axis.

    Args:
        gt: Ground-truth volume with shape (Z, H, W).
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
        gt: Ground-truth volume with shape (Z, H, W).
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
# LOAD VOLUME
# =========================================================


def load_volume(path):
    """
    Load the H and E channels from an HDF5 volume.

    Args:
        path: Path to the input HDF5 volume.

    Returns:
        Tuple containing the H and E channels as float32 arrays.
    """
    # Load both normalized H&E channels into memory for reconstruction.
    with h5py.File(path, "r") as f:

        h = f["H"][:].astype(np.float32)
        e = f["E"][:].astype(np.float32)
    return h, e


# =========================================================
# PROCESS VOLUME
# =========================================================


def process_volume(volume_path, args):
    """
    Reconstruct one H&E volume and calculate evaluation metrics.

    Args:
        volume_path: Path to the input HDF5 volume.
        args: Parsed command-line arguments containing reconstruction settings.

    Returns:
        Dictionary containing H, E, and mean PSNR, SSIM, and HFEN metrics.
    """
    volume_id = volume_path.stem

    print(f"{volume_id}: loading", flush=True)

    h, e = load_volume(volume_path)

    print(f"{volume_id}: start H reconstruction", flush=True)

    h_out = reconstruct_volume(h, stride=args.step)
    print(f"{volume_id}: calculating values for H", flush=True)
    psnr_h = psnr(h, h_out)
    ssim_h = ssim_3d(h, h_out)
    hfen_h = hfen_3d(h, h_out)
    del h, h_out

    print(f"{volume_id}: start E reconstruction", flush=True)

    e_out = reconstruct_volume(e, stride=args.step)
    print(f"{volume_id}: calculating values for E", flush=True)
    psnr_e = psnr(e, e_out)
    ssim_e = ssim_3d(e, e_out)
    hfen_e = hfen_3d(e, e_out)
    del e, e_out
    print(f"{volume_id}: finished", flush=True)
    psnr_mean = (psnr_h + psnr_e) / 2
    ssim_mean = (ssim_h + ssim_e) / 2
    hfen_mean = (hfen_h + hfen_e) / 2
    print(
        f"[{volume_id}] "
        f"PSNR(H/E/Mean): {psnr_h:.2f} / {psnr_e:.2f} / {psnr_mean:.2f} | "
        f"SSIM(H/E/Mean): {ssim_h:.4f} / {ssim_e:.4f} / {ssim_mean:.4f} | "
        f"HFEN(H/E/Mean): {hfen_h:.4f} / {hfen_e:.4f} / {hfen_mean:.4f}",
        flush=True,
    )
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
    """Evaluate shape-based reconstructions for all selected volumes."""

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--selection",
        default="/home/rishabh/Desktop/3D_sparse_sampling_inpainting/Data_creation/INR_selected_volumes.json",
    )

    parser.add_argument(
        "--step",
        type=int,
        default=5,
        help="Sampling interval",
    )
    parser.add_argument("--output_dir", default="./results")

    parser.add_argument("--num_workers", type=int, default=3)

    args = parser.parse_args()
    with open(args.selection) as f:
        selection = json.load(f)

    # Extract the selected volume paths from the JSON configuration.
    volume_paths = [Path(item["path"]) for item in selection["selection"]]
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
    df.to_parquet(output_dir / f"results_ShapeInterpolation.parquet", index=False)
    df.to_csv(output_dir / f"results_ShapeInterpolation.csv", index=False)

    # Calculate mean and standard deviation across all processed volumes.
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
        """Print the aggregated evaluation metrics for the processed volumes."""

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

    # Print and save the final aggregate evaluation summary.
    print_summary("ShapeInterpolation")
    with open(output_dir / "summary_ShapeInterpolation.json", "w") as f:
        json.dump(summary, f, indent=4)


if __name__ == "__main__":
    main()
