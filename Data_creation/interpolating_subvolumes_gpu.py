"""
Sparse Volume Interpolation Pipeline for 3D H&E LSFM Data
---------------------------------------------------------

This script reconstructs sparse volumetric HDF5 pathology data by
performing linear interpolation along the z-axis between existing slices.

Main features:
- GPU-accelerated interpolation using PyTorch
- Multi-GPU parallel processing
- Linear interpolation between non-empty slices
- HDF5 input/output with gzip compression
- Automatic processing of train/validation/test splits
- Efficient multiprocessing with one process per GPU

Input:
    Sparse HDF5 subvolumes containing:
        - H channel
        - E channel

Output:
    Interpolated dense HDF5 subvolumes

Author:
    Luca Frontini

Usage:
    python interpolate_volumes.py --data_folder <PATH_TO_DATA>
"""

import argparse
import os
from glob import glob
from multiprocessing import Process, Queue

import h5py
import torch
from tqdm import tqdm


# ====================
# Volume interpolation
# ====================
def interpolate_volume(vol, device="cuda:0"):
    vol = torch.tensor(vol, dtype=torch.float16, device=device)
    z, y, x = vol.shape
    interpolated = torch.zeros_like(vol, dtype=torch.float16)

    non_zero_slices = torch.nonzero(vol.any(dim=(1, 2))).view(-1).tolist()
    if not non_zero_slices:
        return interpolated.cpu().numpy()

    for idx in range(len(non_zero_slices) - 1):
        z_start = non_zero_slices[idx]
        z_end = non_zero_slices[idx + 1]
        slice_start = vol[z_start]
        slice_end = vol[z_end]
        n_interp = z_end - z_start
        alpha = torch.linspace(0, 1, steps=n_interp + 1, device=device).view(-1, 1, 1)
        interpolated[z_start : z_end + 1] = (
            1 - alpha
        ) * slice_start + alpha * slice_end

    return interpolated.cpu().numpy()


# ====================
# Process one volume
# ====================
def process_volume(h5_file, output_folder, device, queue):
    volume_name = os.path.splitext(os.path.basename(h5_file))[0]
    output_file = os.path.join(output_folder, f"{volume_name}_interpolated.h5")

    # Skip if already processed
    if os.path.exists(output_file):
        print(f"[SKIP] {volume_name} already processed.")
        return volume_name, True, 0
    try:
        with h5py.File(h5_file, "r") as f:
            vol_h = f["H"][()]
            vol_e = f["E"][()]

        interpolated_h = interpolate_volume(vol_h, device=device)
        interpolated_e = interpolate_volume(vol_e, device=device)

        full_path = os.path.join(output_folder, f"{volume_name}_interpolated.h5")
        with h5py.File(full_path, "w") as f:
            f.create_dataset(
                "H",
                data=interpolated_h,
                compression="gzip",
                compression_opts=3,
                chunks=(128, 128, 128),
            )
            f.create_dataset(
                "E",
                data=interpolated_e,
                compression="gzip",
                compression_opts=3,
                chunks=(128, 128, 128),
            )

        queue.put((volume_name, True))
    except Exception as e:
        print(f"[ERROR] {volume_name}: {e}")
        queue.put((volume_name, False))


from multiprocessing import Process, Queue

# ====================
# Runner, 1 Prozess pro GPU
# ====================
from tqdm import tqdm


def run_volumes_parallel(files, output_folder, devices):
    """
    Run volumes on multiple GPUs, 1 process per GPU, with tqdm progress bar.
    """
    queue = Queue()
    results = []

    remaining_files = files.copy()
    active_processes = []

    pbar = tqdm(total=len(files), desc="Interpolating Volumes")

    while remaining_files or active_processes:
        # Start new processes if GPUs are free
        while remaining_files and len(active_processes) < len(devices):
            file_to_process = remaining_files.pop(0)
            device = devices[len(active_processes) % len(devices)]
            p = Process(
                target=process_volume,
                args=(file_to_process, output_folder, device, queue),
            )
            p.start()
            active_processes.append((p, device))

        # Check for finished processes
        for p, device in active_processes[:]:
            if not p.is_alive():
                p.join()
                active_processes.remove((p, device))

        # Collect results and update progress bar
        while not queue.empty():
            result = queue.get()
            results.append(result)
            pbar.update(1)

    pbar.close()
    return results


# ====================
# Main
# ====================
def main():
    parser = argparse.ArgumentParser(
        description="Interpolate sparse 3D H5 volumes on multiple GPUs (1 process per GPU)."
    )
    parser.add_argument("--data_folder", type=str, required=True)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    if args.output is None:
        args.output = args.data_folder

    devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    print(f"Using devices: {devices}")

    splits = ["train", "val", "test"]
    for split in splits:
        input_folder = os.path.join(args.data_folder, split, "sparse")
        output_folder = os.path.join(args.output, split, "interpolated")
        os.makedirs(output_folder, exist_ok=True)

        volume_files = glob(os.path.join(input_folder, "*.h5"))
        print(f"Processing {split}: {len(volume_files)} volumes")

        results = run_volumes_parallel(volume_files, output_folder, devices)
        success_count = sum(1 for _, ok in results if ok)
        print(
            f"Finished {split}: {success_count}/{len(results)} volumes successfully interpolated"
        )


if __name__ == "__main__":
    main()

# python interpolating_subvolumes_gpu.py --data_folder "/media/rishabh/8750e5f0-bb20-4166-a89f-b35438027078/Data_Pathology_3D/subvolumes"
# python interpolating_subvolumes_gpu.py --data_folder "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes"
