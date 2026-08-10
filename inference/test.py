import argparse
import h5py
import numpy as np
import SimpleITK as sitk
import napari
from scipy.ndimage import gaussian_laplace
from skimage.metrics import structural_similarity as ssim

# ---------------------------------------------------------
# Load HDF5 volume
# ---------------------------------------------------------
def load_volume(path):
    with h5py.File(path,"r") as f:

        h = f["H"][:].astype(np.float32)
        e = f["E"][:].astype(np.float32)



    return h, e

# =========================================================
# METRICS
# =========================================================

def psnr(gt,pred):

    mse=np.mean((gt-pred)**2)

    return 10*np.log10(
        gt.max()**2/(mse+1e-8)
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


# ---------------------------------------------------------
# Create sparse volume (every nth slice)
# ---------------------------------------------------------
def create_sparse_volume(volume, step=5):
    return volume[::step]


# ---------------------------------------------------------
# Cubic B-Spline interpolation
# ---------------------------------------------------------
def bspline_reconstruct(sparse_volume, target_shape, step=5):
    """
    Reconstruct volume using cubic B-spline interpolation.

    Parameters
    ----------
    sparse_volume : np.ndarray
        Shape (Nz_sparse, H, W)

    target_shape : tuple
        Shape of original volume (Nz, H, W)

    step : int
        Sampling interval
    """

    sparse_img = sitk.GetImageFromArray(sparse_volume)

    # Original spacing:
    # Sparse slices are step times farther apart.
    sparse_img.SetSpacing((1.0, 1.0, float(step)))

    target_size = [
        target_shape[2],   # X
        target_shape[1],   # Y
        target_shape[0],   # Z
    ]

    target_spacing = (
        1.0,
        1.0,
        1.0,
    )

    reconstructed = sitk.Resample(
        sparse_img,
        target_size,
        sitk.Transform(),
        sitk.sitkBSpline,
        sparse_img.GetOrigin(),
        target_spacing,
        sparse_img.GetDirection(),
        0.0,
        sitk.sitkFloat32,
    )

    return sitk.GetArrayFromImage(reconstructed)





# ---------------------------------------------------------
# Main
# ---------------------------------------------------------
def main():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--volume",
        type=str,
        default="/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/full/c002_B_subvol_006.h5",
        help="Path to HDF5 volume",
    )

    parser.add_argument(
        "--step",
        type=int,
        default=5,
        help="Sampling interval",
    )

    args = parser.parse_args()

    print("Loading volume...")
    h, e = load_volume(args.volume)

    sparse_h = create_sparse_volume(h, args.step)
    sparse_e = create_sparse_volume(e, args.step)
    print("Reconstructing...")
    reconstruction_h = bspline_reconstruct(
        sparse_h,
        h.shape,
        args.step,
    )

    reconstruction_e = bspline_reconstruct(
        sparse_e,
        e.shape,
        args.step,
    )

    reconstruction_h = np.clip(reconstruction_h, 0.0, 1.0)
    reconstruction_e = np.clip(reconstruction_e, 0.0, 1.0)
    #interpolation 
    print("Launching Napari...")

    viewer = napari.Viewer(ndisplay=2)
    viewer.dims.axis_labels = ["Z", "Y", "X"]
    voxel_size = (0.896, 0.896, 0.896)
    viewer.scale_bar.visible = True
    viewer.scale_bar.unit = "µm"
    viewer.add_image(
        reconstruction_h,
        name="Interpolation H",
        rendering="iso",
        colormap="blue",
        opacity=1,
        iso_threshold=0.2,
        scale=voxel_size
    )

    viewer.add_image(
        reconstruction_e,
        name="Interpolation E",
        rendering="iso",
        colormap="pink",
        opacity=1,
        iso_threshold=0.2,
        scale=voxel_size
    )
    print("\n===== METRICS =====")

    print("\nH channel:")
    psnr_h = psnr(h, reconstruction_h)
    print("PSNR:", psnr_h)
    ssim_h = ssim_3d(h, reconstruction_h)
    print("SSIM:", ssim_h)
    hfen_h = hfen_3d(h, reconstruction_h)
    print("HFEN:", hfen_h)

    print("\nE channel:")
    psnr_e = psnr(e, reconstruction_e)
    print("PSNR:", psnr_e)
    ssim_e = ssim_3d(e, reconstruction_e)
    print("SSIM:", ssim_e)
    hfen_e = hfen_3d(e, reconstruction_e)
    print("HFEN:", hfen_e)

    print("\nMEAN:")
    psnr_mean = (psnr_h + psnr_e) / 2
    ssim_mean = (ssim_h + ssim_e) / 2
    hfen_mean = (hfen_h + hfen_e) / 2

    print("PSNR:", psnr_mean)
    print("SSIM:", ssim_mean)
    print("HFEN:", hfen_mean)


if __name__ == "__main__":
    main()