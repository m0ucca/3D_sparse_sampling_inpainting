"""
Sparse Volume Interpolation Pipeline for 3D H&E LSFM Data
----------------------------------------------------------

This script reconstructs sparse volumetric HDF5 pathology data by
performing linear interpolation along the Z-axis between existing slices.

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

Usage:
    python interpolate_subvolumes_gpu.py --data_folder <PATH_TO_DATA>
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
    """
    Linearly interpolate a sparse 3D volume along the Z-axis.

    The function identifies non-empty Z slices and linearly interpolates
    all slices between consecutive valid slices. Computation is performed
    on the specified GPU using PyTorch.

    Args:
        vol: Input 3D volume with dimensions (Z, Y, X).
        device: PyTorch device used for interpolation.

    Returns:
        The interpolated volume as a NumPy array.
    """
    # Move the input volume to the selected GPU using half precision.
    vol = torch.tensor(vol, dtype=torch.float16, device=device)

    # Retrieve the spatial dimensions of the volume.
    z, y, x = vol.shape

    # Initialize the output volume with the same shape and data type.
    interpolated = torch.zeros_like(vol, dtype=torch.float16)

    # Identify all Z slices containing non-zero data.
    non_zero_slices = torch.nonzero(vol.any(dim=(1, 2))).view(-1).tolist()

    # Return an empty volume if no valid slices are present.
    if not non_zero_slices:
        return interpolated.cpu().numpy()

    # Interpolate the volume independently between consecutive valid slices.
    for idx in range(len(non_zero_slices) - 1):
        z_start = non_zero_slices[idx]
        z_end = non_zero_slices[idx + 1]

        # Retrieve the two neighboring valid slices.
        slice_start = vol[z_start]
        slice_end = vol[z_end]

        # Determine the number of Z intervals between the valid slices.
        n_interp = z_end - z_start

        # Generate interpolation weights for all slices in the interval.
        alpha = torch.linspace(0, 1, steps=n_interp + 1, device=device).view(-1, 1, 1)

        # Linearly interpolate between the two valid slices.
        interpolated[z_start : z_end + 1] = (
            1 - alpha
        ) * slice_start + alpha * slice_end

    return interpolated.cpu().numpy()


# ====================
# Process one volume
# ====================
def process_volume(h5_file, output_folder, device, queue):
    """
    Process one sparse HDF5 volume.

    The H and E channels are loaded from the input file, interpolated
    independently along the Z-axis, and stored in a new HDF5 file.

    Args:
        h5_file: Path to the input sparse HDF5 volume.
        output_folder: Directory in which the interpolated volume is saved.
        device: GPU device used for processing.
        queue: Multiprocessing queue used to report the processing result.

    Returns:
        A tuple containing the volume name, success status, and a status value
        when the volume was skipped because an output file already exists.
    """
    # Extract the volume name from the input filename.
    volume_name = os.path.splitext(os.path.basename(h5_file))[0]

    # Construct the expected output filename.
    output_file = os.path.join(output_folder, f"{volume_name}_interpolated.h5")

    # Skip processing if the volume has already been generated.
    # Skip if already processed
    if os.path.exists(output_file):
        print(f"[SKIP] {volume_name} already processed.")
        return volume_name, True, 0
    try:
        # Load the H and E channels from the input HDF5 file.
        with h5py.File(h5_file, "r") as f:
            vol_h = f["H"][()]
            vol_e = f["E"][()]

        # Interpolate the H and E channels independently on the selected GPU.
        interpolated_h = interpolate_volume(vol_h, device=device)
        interpolated_e = interpolate_volume(vol_e, device=device)

        # Construct the final output path.
        full_path = os.path.join(output_folder, f"{volume_name}_interpolated.h5")

        # Save the interpolated channels using gzip compression and chunking.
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

        # Report successful processing to the parent process.
        queue.put((volume_name, True))
    except Exception as e:
        # Report processing errors to the parent process.
        print(f"[ERROR] {volume_name}: {e}")
        queue.put((volume_name, False))


# ====================
# Runner, 1 Prozess pro GPU
# ====================


def run_volumes_parallel(files, output_folder, devices):
    """
    Process multiple volumes in parallel using one process per GPU.

    A queue is used to collect results from worker processes while a
    progress bar tracks the number of completed volumes.

    Args:
        files: List of HDF5 volume paths to process.
        output_folder: Directory for the generated interpolated volumes.
        devices: List of GPU device identifiers.

    Returns:
        A list containing the processing results reported by the workers.
    """
    # Create a multiprocessing queue for communication with worker processes.
    queue = Queue()
    results = []

    # Maintain a list of volumes that have not yet been assigned to a GPU.
    remaining_files = files.copy()
    active_processes = []

    # Initialize the progress bar for the complete volume set.
    pbar = tqdm(total=len(files), desc="Interpolating Volumes")

    while remaining_files or active_processes:
        # Start new processes if GPUs are free
        while remaining_files and len(active_processes) < len(devices):
            file_to_process = remaining_files.pop(0)
            device = devices[len(active_processes) % len(devices)]

            # Create and start one worker process for the selected GPU.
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

    # Close the progress bar after all volumes have been processed.
    pbar.close()
    return results


# ====================
# Main
# ====================
def main():
    """
    Parse command-line arguments and process all dataset splits.

    The function discovers the available GPUs, processes the train,
    validation, and test splits independently, and reports the number
    of successfully interpolated volumes for each split.
    """
    # Define the command-line arguments for the processing pipeline.
    parser = argparse.ArgumentParser(
        description="Interpolate sparse 3D H5 volumes on multiple GPUs (1 process per GPU)."
    )
    parser.add_argument("--data_folder", type=str, required=True)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    # Use the input directory as the output directory if no output is specified.
    if args.output is None:
        args.output = args.data_folder

    # Detect all available CUDA devices.
    devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    print(f"Using devices: {devices}")

    # Process the train, validation, and test splits.
    splits = ["train", "val", "test"]
    for split in splits:
        # Define the input and output directories for the current split.
        input_folder = os.path.join(args.data_folder, split, "sparse")
        output_folder = os.path.join(args.output, split, "interpolated")
        os.makedirs(output_folder, exist_ok=True)

        # Collect all sparse HDF5 volumes in the current split.
        volume_files = glob(os.path.join(input_folder, "*.h5"))
        print(f"Processing {split}: {len(volume_files)} volumes")

        # Process all volumes using the available GPUs.
        results = run_volumes_parallel(volume_files, output_folder, devices)

        # Count successfully interpolated volumes.
        success_count = sum(1 for _, ok in results if ok)
        print(
            f"Finished {split}: {success_count}/{len(results)} volumes successfully interpolated"
        )


if __name__ == "__main__":
    # Start the main processing pipeline.
    main()

# Example command for a dataset stored on an external drive.
# python interpolating_subvolumes_gpu.py --data_folder "/media/rishabh/8750e5f0-bb20-4166-a89f-b35438027078/Data_Pathology_3D/subvolumes"

# Example command for a dataset stored on the SSD.
# python interpolating_subvolumes_gpu.py --data_folder "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes"
