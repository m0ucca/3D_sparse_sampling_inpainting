import h5py
import os
import argparse
from glob import glob
import numpy as np
from multiprocessing import Pool
from tqdm import tqdm


def estimate_percentiles(dataset, n_samples=5000):

    rng = np.random.default_rng(42)

    z_max, y_max, x_max = dataset.shape
    patch_size = 128

    samples = np.empty(
        (n_samples, patch_size * patch_size),
        dtype=np.float32
    )

    for i in tqdm(range(n_samples), desc="Estimating percentiles"):

        z = rng.integers(0, z_max)
        y = rng.integers(0, y_max - patch_size + 1)
        x = rng.integers(0, x_max - patch_size + 1)

        patch = dataset[
            z,
            y:y + patch_size,
            x:x + patch_size
        ]

        samples[i] = patch.reshape(-1)

    return np.percentile(samples, [0.5, 99.5])


def normalize_file(input_path, output_path, chunk_depth=32):

    with h5py.File(input_path, "r") as fin:

        src = fin["image"]

        min_val, max_val = estimate_percentiles(src)

        print(f"{os.path.basename(input_path)}")
        print(f"min={min_val}, max={max_val}")

        with h5py.File(output_path, "w") as fout:

            # copy attributes
            for k, v in fin.attrs.items():
                fout.attrs[k] = v

            dst = fout.create_dataset(
                "image",
                shape=src.shape,
                dtype=np.float16,
                chunks=(32, 128, 128),
                compression="gzip",
                compression_opts=3,
            )

            z_max = src.shape[0]

            scale = max_val - min_val + 1e-8

            for z0 in range(0, z_max, chunk_depth):

                z1 = min(z0 + chunk_depth, z_max)

                print(f"Writing slices {z0}:{z1}")

                # IMPORTANT:
                # explicitly materialize numpy array
                block = np.array(
                    src[z0:z1, :, :],
                    dtype=np.float32
                )

                # normalize
                np.clip(block, min_val, max_val, out=block)

                block -= min_val
                block /= scale

                # explicit slicing
                dst[z0:z1, :, :] = block

                # force disk write
                fout.flush()

            fout.attrs["min"] = float(min_val)
            fout.attrs["max"] = float(max_val)

    # verification step
    with h5py.File(output_path, "r") as f:

        test = f["image"][0:1]

        print(
            f"VERIFY {os.path.basename(output_path)} | "
            f"shape={test.shape} "
            f"min={test.min()} "
            f"max={test.max()}"
        )


def process_file(full_path):

    # avoid renormalizing normalized files
    if full_path.endswith("_normalized.h5"):
        return

    output_path = full_path.replace(".h5", "_normalized.h5")
    if os.path.exists(output_path):
        print(f"Skipping (already exists): {os.path.basename(output_path)}")
        return

    print(f"Normalizing {os.path.basename(full_path)}")

    normalize_file(full_path, output_path)

    print(f"Done {os.path.basename(full_path)}")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data_folder",
        type=str,
        required=True
    )

    parser.add_argument(
        "--nproc",
        type=int,
        default=1
    )

    args = parser.parse_args()

    splits = ["train", "val", "test"]

    for split in splits:

        input_folder = os.path.join(
            args.data_folder,
            split,
            "full"
        )

        print(f"\nProcessing {split}")

        volume_files = sorted(
            glob(os.path.join(input_folder, "*.h5"))
        )

        # IMPORTANT:
        # skip already normalized files
        volume_files = [
            f for f in volume_files
            if not f.endswith("_normalized.h5")
        ]

        print(f"Found {len(volume_files)} volumes")

        with Pool(args.nproc) as pool:
            pool.map(process_file, volume_files)


if __name__ == "__main__":
    main()