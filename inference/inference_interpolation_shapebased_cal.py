"""
Shape-Based Interpolation (SBI) & Shape-Based Averaging (SBA)
for Multidimensional Grey-Level Images.

Reference:
    Grevera, G. J., & Udupa, J. K. (1996). 
    Shape-Based Interpolation of Multidimensional Grey-Level Images. 
    IEEE Transactions on Medical Imaging, 15(6), 881–892.
"""

import numpy as np
from scipy.ndimage import distance_transform_edt
from tqdm import tqdm
import argparse
import h5py
from skimage.metrics import structural_similarity as ssim
from scipy.ndimage import gaussian_laplace
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
import pandas as pd

def quantize_slice(slice_float: np.ndarray) -> np.ndarray:
    """
    Step 1: Quantization
    Converts a float32 slice in range [0, 1] to uint8 [0, 255].

    Args:
        slice_float: 2D array of shape (H, W), dtype float32.

    Returns:
        2D array of shape (H, W), dtype uint8.
    """
    clipped = np.clip(slice_float, 0.0, 1.0)
    return np.round(clipped * 255.0).astype(np.uint8)


def lift_slice(slice_uint8: np.ndarray, num_levels: int = 256) -> np.ndarray:
    """
    Step 2: Lifting
    Lifts a 2D gray-level image into a 3D binary volume of shape (num_levels, H, W).
    For a pixel with gray value g, creates a column of ones of height g.

    Vectorized Implementation:
        Compares grid of levels (256, 1, 1) against slice (1, H, W).

    Args:
        slice_uint8: 2D array of shape (H, W), dtype uint8.
        num_levels: Number of discrete gray levels (default 256).

    Returns:
        3D boolean array of shape (num_levels, H, W).
    """
    levels = np.arange(num_levels, dtype=np.uint16)[:, None, None]
    return levels < slice_uint8[None, :, :]


def compute_signed_distance(lifted_binary: np.ndarray) -> np.ndarray:
    """
    Step 3: Signed Distance Transform (3D EDT)
    Computes the 3D Euclidean signed distance transform of the lifted binary volume.

    Formula:
        signed_distance = inside - outside
        inside  = distance to nearest background (0)
        outside = distance to nearest foreground (1)

    Args:
        lifted_binary: 3D boolean array of shape (256, H, W).

    Returns:
        3D float32 array of shape (256, H, W) containing signed distance values.
    """
    # Distance inside foreground (1s) to nearest background (0s)
    inside = distance_transform_edt(lifted_binary).astype(np.float32)

    # Distance outside foreground (0s) to nearest foreground (1s)
    outside = distance_transform_edt(~lifted_binary).astype(np.float32)

    return inside - outside


def interpolate_distance_fields(
    sdt0: np.ndarray, sdt1: np.ndarray, alpha: float
) -> np.ndarray:
    """
    Step 4: Distance Field Linear Interpolation
    Linearly interpolates two 3D signed distance fields.

    Args:
        sdt0: Signed distance transform at slice k.
        sdt1: Signed distance transform at slice k + stride.
        alpha: Fractional interpolation weight in range (0, 1).

    Returns:
        3D float32 array of shape (256, H, W).
    """
    return (1.0 - alpha) * sdt0 + alpha * sdt1


def threshold_distance_field(
    sdt_interp: np.ndarray, zero_is_fg: bool = False
) -> np.ndarray:
    """
    Step 5: Thresholding
    Converts interpolated distance field back to a binary volume.

    Args:
        sdt_interp: Interpolated signed distance field.
        zero_is_fg: False for SB0 (distance > 0), True for SB1 (distance >= 0).

    Returns:
        3D boolean array of shape (256, H, W).
    """
    if zero_is_fg:
        return sdt_interp >= 0.0
    return sdt_interp > 0.0


def collapse_lifted(lifted_binary: np.ndarray) -> np.ndarray:
    """
    Step 6: Collapse
    Reverses the lifting operation. The reconstructed gray level equals
    the height of ones in the binary column (sum along level axis).

    Args:
        lifted_binary: 3D boolean array of shape (256, H, W).

    Returns:
        2D uint8 array of shape (H, W).
    """
    return np.sum(lifted_binary, axis=0).astype(np.uint8)


def reconstruct_slice_sba(
    sdt0: np.ndarray, sdt1: np.ndarray, alpha: float
) -> np.ndarray:
    """
    Step 7: Shape-Based Averaging (SBA)
    Computes both SB0 and SB1 variants, collapses them, and returns their average.

    Args:
        sdt0: Signed distance field at k_start.
        sdt1: Signed distance field at k_end.
        alpha: Interpolation fraction between 0.0 and 1.0.

    Returns:
        2D float32 array of shape (H, W), normalized in [0, 1].
    """
    sdt_interp = interpolate_distance_fields(sdt0, sdt1, alpha)

    # SB0 variant (zero treated as background)
    bin_sb0 = threshold_distance_field(sdt_interp, zero_is_fg=False)
    gray_sb0 = collapse_lifted(bin_sb0).astype(np.float32)

    # SB1 variant (zero treated as foreground)
    bin_sb1 = threshold_distance_field(sdt_interp, zero_is_fg=True)
    gray_sb1 = collapse_lifted(bin_sb1).astype(np.float32)

    # Average of SB0 and SB1
    sba_gray = (gray_sb0 + gray_sb1) / 2.0

    # Map uint8 range [0, 255] back to float32 [0, 1]
    return sba_gray / 255.0


def interpolate_between_slices(
    slice_start: np.ndarray,
    slice_end: np.ndarray,
    num_intermediate: int
):
    """
    Interpolates missing slices between two known slices.

    Args:
        slice_start: (H,W) first known slice
        slice_end: (H,W) second known slice
        num_intermediate: number of slices to generate

    Returns:
        Array of shape (num_intermediate,H,W)
    """
    print(f"computing first distance transform", flush=True)
    sdt_start = compute_signed_distance(
        lift_slice(
            quantize_slice(slice_start)
        )
    )

    sdt_end = compute_signed_distance(
        lift_slice(
            quantize_slice(slice_end)
        )
    )


    interpolated = []

    for i in range(1, num_intermediate + 1):

        alpha = i / (num_intermediate + 1)

        new_slice = reconstruct_slice_sba(
            sdt_start,
            sdt_end,
            alpha
        )

        interpolated.append(new_slice)


    return np.stack(interpolated, axis=0)
def reconstruct_volume(volume, stride=5):

    D, H, W = volume.shape

    output = np.zeros_like(volume)

    known_indices = list(range(0, D, stride))


    # copy known slices 
    for z in known_indices:
        output[z] = volume[z]


    # first STD
    z0 = known_indices[0]

    sdt_start = compute_signed_distance(
        lift_slice(
            quantize_slice(volume[z0])
        )
    )


    for idx in tqdm(
        range(len(known_indices)-1),
        desc="Reconstructing volume"
    ):

        z0 = known_indices[idx]
        z1 = known_indices[idx+1]


        # next STD only calcualted once 
        sdt_end = compute_signed_distance(
            lift_slice(
                quantize_slice(volume[z1])
            )
        )


        # get missing slcies 
        for i in range(1, stride):

            alpha = i / stride

            output[z0+i] = reconstruct_slice_sba(
                sdt_start,
                sdt_end,
                alpha
            )


        # end std becomes start std 
        sdt_start = sdt_end


    return output
# =========================================================
# METRICS
# =========================================================

def psnr(gt,pred):

    mse=np.mean((gt-pred)**2)

    return 10*np.log10(
        1**2/(mse+1e-8)
    )


def ssim_3d(gt, pred):

    scores = []

    for z in range(gt.shape[0]):


        scores.append(
            ssim(
                gt[z],
                pred[z],
                data_range=1
            )
        )

    return float(np.mean(scores))


def hfen_3d(gt,pred,sigma=1.5):

    gt_log=gaussian_laplace(gt,sigma)
    pred_log=gaussian_laplace(pred,sigma)

    return np.linalg.norm(gt_log-pred_log)/(np.linalg.norm(gt_log)+1e-8)
# =========================================================
# PROCESS VOLUME
# =========================================================
def process_volume(volume_path, args):
    volume_id = volume_path.stem

    print(f"{volume_id}: loading", flush=True)

    h, e = load_volume(volume_path)

    print(f"{volume_id}: start H reconstruction", flush=True)

    h_out = reconstruct_volume(h, stride=args.step)
    print(f"{volume_id}: calculating values for H", flush=True)
    psnr_h=psnr(h,h_out)
    ssim_h=ssim_3d(h,h_out)
    hfen_h=hfen_3d(h,h_out)
    del h,h_out

    print(f"{volume_id}: start E reconstruction", flush=True)

    e_out = reconstruct_volume(e, stride=args.step)
    print(f"{volume_id}: calculating values for E", flush=True)
    psnr_e=psnr(e,e_out)
    ssim_e=ssim_3d(e,e_out)
    hfen_e=hfen_3d(e,e_out)
    del e,e_out
    print(f"{volume_id}: finished", flush=True)
    psnr_mean = (psnr_h + psnr_e) / 2
    ssim_mean = (ssim_h + ssim_e) / 2
    hfen_mean = (hfen_h + hfen_e) / 2
    print(
    f"[{volume_id}] "
    f"PSNR(H/E/Mean): {psnr_h:.2f} / {psnr_e:.2f} / {psnr_mean:.2f} | "
    f"SSIM(H/E/Mean): {ssim_h:.4f} / {ssim_e:.4f} / {ssim_mean:.4f} | "
    f"HFEN(H/E/Mean): {hfen_h:.4f} / {hfen_e:.4f} / {hfen_mean:.4f}",
    flush=True)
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
def load_volume(path):
    with h5py.File(path,"r") as f:

        h = f["H"][:].astype(np.float32)
        e = f["E"][:].astype(np.float32)
    return h, e
def main():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--selection",
        default="/home/rishabh/Desktop/3D_sparse_sampling_inpainting/Data_creation/INR_selected_volumes.json"
    )

    parser.add_argument(
        "--step",
        type=int,
        default=5,
        help="Sampling interval",
    )
    parser.add_argument(
        "--output_dir",
        default="./results"
    )

    parser.add_argument(
        "--num_workers",
        type=int,
        default=3
    )

    args = parser.parse_args()
    with open(args.selection) as f:
        selection = json.load(f)

    volume_paths = [
        Path(item["path"])
        for item in selection["selection"]
    ]
    with ProcessPoolExecutor(max_workers=args.num_workers) as executor:
        results = list(
            tqdm(
                executor.map(
                    process_volume,
                    volume_paths,
                    repeat(args)
                ),
                total=len(volume_paths)
            )
        )
    # =====================================================
    # SAVING AND SUMMARY
    # =====================================================
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(results)
    df.to_parquet(
        output_dir / f"results_ShapeInterpolation.parquet",
        index=False
    )
    df.to_csv(
        output_dir / f"results_ShapeInterpolation.csv",
        index=False
    )

    summary = {}


    for metric in [
            "psnr_h", "psnr_e", "psnr_mean",
            "ssim_h", "ssim_e", "ssim_mean",
            "hfen_h", "hfen_e", "hfen_mean"]:

        summary[f"{metric}_mean"] = float(df[metric].mean())
        summary[f"{metric}_std"] = float(df[metric].std())
    def print_summary(name):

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
        print(f"PSNR : {summary[f'psnr_mean_mean']:.2f} ± {summary[f'psnr_mean_std']:.2f}")
        print(f"SSIM : {summary[f'ssim_mean_mean']:.4f} ± {summary[f'ssim_mean_std']:.4f}")
        print(f"HFEN : {summary[f'hfen_mean_mean']:.4f} ± {summary[f'hfen_mean_std']:.4f}")
    print_summary("ShapeInterpolation")
    with open(output_dir / "summary_ShapeInterpolation.json", "w") as f:
        json.dump(summary, f, indent=4)



if __name__ == "__main__":
    main()

