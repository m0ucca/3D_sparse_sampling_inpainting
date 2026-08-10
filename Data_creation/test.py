import argparse
import h5py
import numpy as np
import SimpleITK as sitk


# ------------------------------------------------------------
# Load ROI from HDF5
# ------------------------------------------------------------
def load_roi(path, y0, x0, size):

    with h5py.File(path, "r") as f:
        vol = f["image"][:, y0:y0+size, x0:x0+size]

        return vol.astype(np.float32)


# ------------------------------------------------------------
# B-Spline reconstruction
# ------------------------------------------------------------
def bspline_reconstruct(volume, step=5):

    sparse = volume[::step]

    img = sitk.GetImageFromArray(sparse)

    img.SetSpacing((1.0, 1.0, float(step)))

    target_size = [
        volume.shape[2],
        volume.shape[1],
        volume.shape[0],
    ]

    rec = sitk.Resample(
        img,
        target_size,
        sitk.Transform(),
        sitk.sitkBSpline,
        img.GetOrigin(),
        (1.0, 1.0, 1.0),
        img.GetDirection(),
        0.0,
        sitk.sitkFloat32,
    )

    return sitk.GetArrayFromImage(rec)


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--volume", required=True)
    parser.add_argument("--step", type=int, default=5)

    parser.add_argument("--outer_size", type=int, default=1024)
    parser.add_argument("--inner_size", type=int, default=512)

    parser.add_argument("--y", type=int, default=2000)
    parser.add_argument("--x", type=int, default=3000)

    args = parser.parse_args()

    print("Loading outer block...")

    outer = load_roi(
        args.volume,
        args.y,
        args.x,
        args.outer_size
    )

    print("Outer shape:", outer.shape)

    print("Reconstructing outer block...")
    rec_outer = bspline_reconstruct(
        outer,
        args.step
    )

    margin = (args.outer_size - args.inner_size) // 2

    test_regions = {
        "center": (
            slice(margin, margin + args.inner_size),
            slice(margin, margin + args.inner_size),
        ),
        "top_left": (
            slice(0, args.inner_size),
            slice(0, args.inner_size),
        ),
        "top_right": (
            slice(0, args.inner_size),
            slice(args.outer_size - args.inner_size, args.outer_size),
        ),
        "bottom_left": (
            slice(args.outer_size - args.inner_size, args.outer_size),
            slice(0, args.inner_size),
        ),
        "bottom_right": (
            slice(args.outer_size - args.inner_size, args.outer_size),
            slice(args.outer_size - args.inner_size, args.outer_size),
        ),
    }

    print()
    print("=" * 60)
    print("Testing tile independence")
    print("=" * 60)

    for name, (ys, xs) in test_regions.items():

        print(f"\nTesting: {name}")

        inner = outer[:, ys, xs]

        rec_inner = bspline_reconstruct(
            inner,
            args.step
        )

        crop_outer = rec_outer[:, ys, xs]

        diff = np.abs(crop_outer - rec_inner)

        print(f"Max diff       : {diff.max():.10e}")
        print(f"Mean diff      : {diff.mean():.10e}")
        print(f"RMSE           : {np.sqrt(np.mean(diff**2)):.10e}")
        print(f"Diff voxels    : {np.count_nonzero(diff > 1e-6)}")


if __name__ == "__main__":
    main()