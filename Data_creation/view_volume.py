import argparse
import h5py
import numpy as np
import napari


def get_slice_indices(center, n):
    half = n // 2
    return list(range(center - half, center + half + 1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=str, default="/media/rishabh/SSD_1/XU2024/test/full/M271_MoE_P620_normalized.h5")
    parser.add_argument("--dataset", type=str, default="image")
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--scale", type=float, nargs=3, default=(5, 1.1152, 1.1152))

    args = parser.parse_args()

    with h5py.File(args.path, "r") as f:
        dset = f[args.dataset]

        print("shape:", dset.shape, "dtype:", dset.dtype)
        print("Loading Volume")
        cz, cy, cx = np.array(dset.shape) // 2
        z_idx = get_slice_indices(cz, args.n)
        print(f"z_idx={z_idx}")
        y_idx = get_slice_indices(cy, args.n)
        print(f"y_idx={y_idx}")
        x_idx = get_slice_indices(cx, args.n)
        print(f"x_idx={x_idx}")

        # ---- lazy loading ONLY needed slices ----
        z_slices = dset[z_idx, :, :]
        y_slices = dset[:, y_idx, :]
        x_slices = dset[:, :, x_idx]
        print("z:", z_slices.shape)
        print("y:", y_slices.shape)
        print("x:", x_slices.shape)

    viewer = napari.Viewer()

    sz, sy, sx = args.scale
    half = args.n // 2
    translate_x= (cx-half)*sx
    translate_y= (cy-half)*sy
    translate_z= (cz-half)*sz
    viewer.add_image(
        z_slices,
        scale=args.scale,
        translate=(translate_z, 0, 0)
    )

    viewer.add_image(
        y_slices,
        scale=args.scale,
        translate=(0, translate_y, 0)
    )

    viewer.add_image(
        x_slices,
        scale=args.scale,
        translate=(0, 0, translate_x)
    )

    napari.run()




if __name__ == "__main__":
    main()

#python view_volume.py --path "/media/rishabh/SSD_1/XU2024/train/downsampled_256/M260_MoE_P60_normalized_downsampled.h5" --n 200 --scale 1 1 1
#python view_volume.py --path "/media/rishabh/SSD_1/XU2024/test/downsampled_256/M271_MoE_P620_normalized_downsampled.h5" --n 20 --scale 1 1 1

