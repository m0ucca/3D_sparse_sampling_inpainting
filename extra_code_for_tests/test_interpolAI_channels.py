
#!/usr/bin/env python3
"""
Extended InterpolAI test comparing three RGB-to-grayscale conversions
across three volumes and both H&E channels.

Variants:
1. Channel 0
2. Mean of all three output channels
3. Standard RGB luminance

Each missing slice is compared against the corresponding GT slice
using PSNR and SSIM.
"""

import h5py
import numpy as np
import tensorflow as tf
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


# ==========================================================
# CONFIGURATION
# ==========================================================

MODEL_PATH = "/home/rishabh/Desktop/InterpolAI/interpolation/model"

VOLUME_PATHS = [
    (
        "/media/rishabh/SSD_1/Data_Pathology_3D/"
        "subvolumes/test/full/c001_D_subvol_001.h5"
    ),
    (
        "/media/rishabh/SSD_1/Data_Pathology_3D/"
        "subvolumes/test/full/c002_B_subvol_006.h5"
    ),
    (
        "/media/rishabh/SSD_1/Data_Pathology_3D/"
        "subvolumes/test/full/c004_D_subvol_001.h5"
    ),
]

SPARSE_STEP = 5

CHANNELS = ["H", "E"]

# Number of sparse intervals tested in each volume.
NUM_BLOCKS = 20


# ==========================================================
# GRAYSCALE CONVERSIONS
# ==========================================================


def channel_0(image):
    """Return the first output channel."""
    return image[..., 0]


def channel_mean(image):
    """Return the mean of all three output channels."""
    return np.mean(image, axis=-1)


def luminance(image):
    """Convert RGB output to standard luminance grayscale."""
    return (
        0.299 * image[..., 0]
        + 0.587 * image[..., 1]
        + 0.114 * image[..., 2]
    )


# ==========================================================
# INTERPOLATION
# ==========================================================


def interpolate_slice(model, slice0, slice1, time_value):
    """Run InterpolAI for one intermediate slice."""

    image0 = np.repeat(slice0[..., None], 3, axis=-1)
    image1 = np.repeat(slice1[..., None], 3, axis=-1)

    input_data = {
        "time": np.array([[time_value]], dtype=np.float32),
        "x0": image0[None, ...].astype(np.float32),
        "x1": image1[None, ...].astype(np.float32),
    }

    result = model(input_data)

    return result["image"][0].numpy()


# ==========================================================
# METRICS
# ==========================================================


def calculate_metrics(prediction, target):
    """Calculate PSNR and SSIM."""

    psnr = peak_signal_noise_ratio(
        target,
        prediction,
        data_range=1.0,
    )

    ssim = structural_similarity(
        target,
        prediction,
        data_range=1.0,
    )

    return psnr, ssim


# ==========================================================
# START POSITIONS
# ==========================================================


def get_start_positions(depth):
    """Select sparse intervals distributed across the volume."""

    max_start = depth - SPARSE_STEP - 1

    possible_positions = np.arange(
        0,
        max_start + 1,
        SPARSE_STEP,
    )

    if len(possible_positions) <= NUM_BLOCKS:
        return possible_positions.tolist()

    indices = np.linspace(
        0,
        len(possible_positions) - 1,
        NUM_BLOCKS,
        dtype=int,
    )

    return possible_positions[indices].tolist()


# ==========================================================
# SINGLE CHANNEL
# ==========================================================


def evaluate_channel(model, volume, channel_name):
    """Evaluate all grayscale variants for one H&E channel."""

    depth = volume.shape[0]
    start_positions = get_start_positions(depth)

    variants = {
        "Channel 0": channel_0,
        "Mean": channel_mean,
        "Luminance": luminance,
    }

    results = {
        name: {
            "psnr": [],
            "ssim": [],
        }
        for name in variants
    }

    slice_results = []

    total_slices = len(start_positions) * (SPARSE_STEP - 1)
    current_slice = 0

    for block_idx, z0 in enumerate(start_positions, start=1):

        z1 = z0 + SPARSE_STEP

        slice0 = volume[z0]
        slice1 = volume[z1]

        print(
            f"\nBlock {block_idx}/{len(start_positions)}: "
            f"z={z0} -> z={z1}"
        )

        for z in range(z0 + 1, z1):

            current_slice += 1

            time_value = (z - z0) / SPARSE_STEP

            print(
                f"  [{current_slice}/{total_slices}] "
                f"z={z}, t={time_value:.2f}"
            )

            output_rgb = interpolate_slice(
                model,
                slice0,
                slice1,
                time_value,
            )

            target = volume[z]

            current_results = {}

            for name, conversion in variants.items():

                prediction = conversion(output_rgb).astype(
                    np.float32
                )

                psnr, ssim = calculate_metrics(
                    prediction,
                    target,
                )

                results[name]["psnr"].append(psnr)
                results[name]["ssim"].append(ssim)

                current_results[name] = {
                    "psnr": psnr,
                    "ssim": ssim,
                }

            slice_results.append(
                {
                    "z": z,
                    "results": current_results,
                }
            )

    return results, slice_results


# ==========================================================
# PRINT SUMMARY
# ==========================================================


def print_summary(results, title):
    """Print statistical summary for a set of results."""

    print("\n" + "=" * 85)
    print(title)
    print("=" * 85)

    print(
        f"{'Variant':<15}"
        f"{'Mean PSNR':>12}"
        f"{'Std PSNR':>12}"
        f"{'Median PSNR':>14}"
        f"{'Mean SSIM':>12}"
        f"{'Std SSIM':>12}"
        f"{'Median SSIM':>14}"
    )

    print("-" * 85)

    for name in results:

        psnr_values = np.array(results[name]["psnr"])
        ssim_values = np.array(results[name]["ssim"])

        print(
            f"{name:<15}"
            f"{np.mean(psnr_values):>12.3f}"
            f"{np.std(psnr_values):>12.3f}"
            f"{np.median(psnr_values):>14.3f}"
            f"{np.mean(ssim_values):>12.5f}"
            f"{np.std(ssim_values):>12.5f}"
            f"{np.median(ssim_values):>14.5f}"
        )


# ==========================================================
# WIN COUNTS
# ==========================================================


def calculate_win_counts(results, slice_results):
    """Calculate per-slice best counts."""

    psnr_wins = {name: 0 for name in results}
    ssim_wins = {name: 0 for name in results}

    for result in slice_results:

        psnr_values = {
            name: result["results"][name]["psnr"]
            for name in results
        }

        ssim_values = {
            name: result["results"][name]["ssim"]
            for name in results
        }

        max_psnr = max(psnr_values.values())
        max_ssim = max(ssim_values.values())

        for name in results:

            if np.isclose(
                psnr_values[name],
                max_psnr,
                rtol=0,
                atol=1e-10,
            ):
                psnr_wins[name] += 1

            if np.isclose(
                ssim_values[name],
                max_ssim,
                rtol=0,
                atol=1e-10,
            ):
                ssim_wins[name] += 1

    return psnr_wins, ssim_wins


# ==========================================================
# DIFFERENCE TO CHANNEL 0
# ==========================================================


def print_difference_to_channel_0(results, title):
    """Print differences relative to Channel 0."""

    baseline_psnr = np.array(
        results["Channel 0"]["psnr"]
    )

    baseline_ssim = np.array(
        results["Channel 0"]["ssim"]
    )

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

    for name in ["Mean", "Luminance"]:

        psnr_values = np.array(
            results[name]["psnr"]
        )

        ssim_values = np.array(
            results[name]["ssim"]
        )

        psnr_diff = psnr_values - baseline_psnr
        ssim_diff = ssim_values - baseline_ssim

        print(f"\n{name} vs Channel 0:")

        print(
            f"  Mean PSNR difference: "
            f"{np.mean(psnr_diff):+.5f} dB"
        )

        print(
            f"  Mean SSIM difference: "
            f"{np.mean(ssim_diff):+.6f}"
        )

        print(
            f"  PSNR better on: "
            f"{np.sum(psnr_diff > 0)}/{len(psnr_diff)} slices"
        )

        print(
            f"  SSIM better on: "
            f"{np.sum(ssim_diff > 0)}/{len(ssim_diff)} slices"
        )


# ==========================================================
# MAIN
# ==========================================================


def main():
    print("Loading InterpolAI model...")
    model = tf.saved_model.load(MODEL_PATH)

    print("\nStarting H&E three-volume comparison.")

    variants = {
        "Channel 0": channel_0,
        "Mean": channel_mean,
        "Luminance": luminance,
    }

    # Combined results for each H&E channel.
    combined_results = {
        channel: {
            name: {
                "psnr": [],
                "ssim": [],
            }
            for name in variants
        }
        for channel in CHANNELS
    }

    # Results combined across H and E.
    all_results = {
        name: {
            "psnr": [],
            "ssim": [],
        }
        for name in variants
    }

    volume_results = {}

    # ======================================================
    # EVALUATE ALL VOLUMES AND BOTH CHANNELS
    # ======================================================

    for volume_path in VOLUME_PATHS:

        volume_name = volume_path.split("/")[-1]

        print("\n" + "#" * 85)
        print(f"VOLUME: {volume_name}")
        print("#" * 85)

        with h5py.File(volume_path, "r") as f:

            volume_results[volume_name] = {}

            for channel_name in CHANNELS:

                print("\n" + "-" * 75)
                print(
                    f"CHANNEL: {channel_name} | "
                    f"VOLUME: {volume_name}"
                )
                print("-" * 75)

                volume = f[channel_name][:].astype(
                    np.float32
                )

                results, slice_results = evaluate_channel(
                    model,
                    volume,
                    channel_name,
                )

                volume_results[volume_name][channel_name] = (
                    results
                )

                # Add to channel-specific combined results.
                for name in results:

                    combined_results[channel_name][name][
                        "psnr"
                    ].extend(results[name]["psnr"])

                    combined_results[channel_name][name][
                        "ssim"
                    ].extend(results[name]["ssim"])

                    # Add to combined H+E results.
                    all_results[name]["psnr"].extend(
                        results[name]["psnr"]
                    )

                    all_results[name]["ssim"].extend(
                        results[name]["ssim"]
                    )

                print_summary(
                    results,
                    f"SUMMARY: {volume_name} | {channel_name}",
                )

                psnr_wins, ssim_wins = calculate_win_counts(
                    results,
                    slice_results,
                )

                print("\nPer-slice best:")
                for name in variants:
                    print(
                        f"  {name:<12} | "
                        f"PSNR: {psnr_wins[name]:3d} | "
                        f"SSIM: {ssim_wins[name]:3d}"
                    )

    # ======================================================
    # COMBINED H RESULTS
    # ======================================================

    print_summary(
        combined_results["H"],
        "COMBINED H CHANNEL: ALL THREE VOLUMES",
    )

    # ======================================================
    # COMBINED E RESULTS
    # ======================================================

    print_summary(
        combined_results["E"],
        "COMBINED E CHANNEL: ALL THREE VOLUMES",
    )

    # ======================================================
    # COMBINED H + E RESULTS
    # ======================================================

    print_summary(
        all_results,
        "COMBINED H + E: ALL THREE VOLUMES",
    )

    # ======================================================
    # WIN COUNTS FOR H, E, AND H+E
    # ======================================================

    print("\n" + "=" * 85)
    print("PER-SLICE BEST COUNTS")
    print("=" * 85)

    print(
        f"{'Dataset':<20}"
        f"{'Variant':<15}"
        f"{'PSNR best':>15}"
        f"{'SSIM best':>15}"
    )

    print("-" * 65)

    for channel_name in CHANNELS:

        results = combined_results[channel_name]

        # Reconstruct per-slice values for the combined channel.
        psnr_wins = {name: 0 for name in results}
        ssim_wins = {name: 0 for name in results}

        num_slices = len(
            results["Channel 0"]["psnr"]
        )

        for idx in range(num_slices):

            psnr_values = {
                name: results[name]["psnr"][idx]
                for name in results
            }

            ssim_values = {
                name: results[name]["ssim"][idx]
                for name in results
            }

            max_psnr = max(psnr_values.values())
            max_ssim = max(ssim_values.values())

            for name in results:

                if np.isclose(
                    psnr_values[name],
                    max_psnr,
                    rtol=0,
                    atol=1e-10,
                ):
                    psnr_wins[name] += 1

                if np.isclose(
                    ssim_values[name],
                    max_ssim,
                    rtol=0,
                    atol=1e-10,
                ):
                    ssim_wins[name] += 1

        for name in results:

            print(
                f"{channel_name:<20}"
                f"{name:<15}"
                f"{psnr_wins[name]:>15}"
                f"{ssim_wins[name]:>15}"
            )

    # H + E combined.
    psnr_wins = {name: 0 for name in all_results}
    ssim_wins = {name: 0 for name in all_results}

    num_slices = len(
        all_results["Channel 0"]["psnr"]
    )

    for idx in range(num_slices):

        psnr_values = {
            name: all_results[name]["psnr"][idx]
            for name in all_results
        }

        ssim_values = {
            name: all_results[name]["ssim"][idx]
            for name in all_results
        }

        max_psnr = max(psnr_values.values())
        max_ssim = max(ssim_values.values())

        for name in all_results:

            if np.isclose(
                psnr_values[name],
                max_psnr,
                rtol=0,
                atol=1e-10,
            ):
                psnr_wins[name] += 1

            if np.isclose(
                ssim_values[name],
                max_ssim,
                rtol=0,
                atol=1e-10,
            ):
                ssim_wins[name] += 1

    print("-" * 65)

    for name in all_results:

        print(
            f"{'H + E':<20}"
            f"{name:<15}"
            f"{psnr_wins[name]:>15}"
            f"{ssim_wins[name]:>15}"
        )

    # ======================================================
    # DIFFERENCE TO CHANNEL 0
    # ======================================================

    print_difference_to_channel_0(
        combined_results["H"],
        "H CHANNEL: DIFFERENCE TO CHANNEL 0",
    )

    print_difference_to_channel_0(
        combined_results["E"],
        "E CHANNEL: DIFFERENCE TO CHANNEL 0",
    )

    print_difference_to_channel_0(
        all_results,
        "H + E: DIFFERENCE TO CHANNEL 0",
    )

    # ======================================================
    # VOLUME + CHANNEL SUMMARY
    # ======================================================

    print("\n" + "=" * 90)
    print("VOLUME + CHANNEL SUMMARY")
    print("=" * 90)

    print(
        f"{'Volume':<32}"
        f"{'Channel':<10}"
        f"{'Variant':<15}"
        f"{'PSNR':>10}"
        f"{'SSIM':>10}"
    )

    print("-" * 82)

    for volume_name, channels in volume_results.items():

        for channel_name, results in channels.items():

            for name in results:

                mean_psnr = np.mean(
                    results[name]["psnr"]
                )

                mean_ssim = np.mean(
                    results[name]["ssim"]
                )

                print(
                    f"{volume_name:<32}"
                    f"{channel_name:<10}"
                    f"{name:<15}"
                    f"{mean_psnr:>10.3f}"
                    f"{mean_ssim:>10.5f}"
                )

    print("\n" + "=" * 85)
    print("TEST FINISHED")
    print("=" * 85)


if __name__ == "__main__":
    main()

