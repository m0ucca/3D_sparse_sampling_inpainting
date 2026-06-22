import torch
import numpy as np
import argparse
import h5py
import json
from pathlib import Path
import re
import napari
from src.model_densenet import DenseNet
from src.model_densenet import DenseNet_with_global
from tqdm import tqdm


# =========================================================
# CONFIG
# =========================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model_config = {
    "num_dense_blocks": 5,
    "num_layers_per_block": 5,
    "number_of_channels": 10,
    "channels": "HE",   # supports H, E, HE
    "n_heads": 4
}


# =========================================================
# GAUSSIAN WEIGHTS (for overlap fusion)
# =========================================================
def gaussian_1d(length, sigma=None):
    if sigma is None:
        sigma = length / 6

    x = np.arange(length)
    center = (length - 1) / 2
    g = np.exp(-0.5 * ((x - center) / sigma) ** 2)
    return g


def gaussian_3d(dz, dy, dx):
    gz = gaussian_1d(dz)
    gy = gaussian_1d(dy)
    gx = gaussian_1d(dx)

    return (
        gz[:, None, None] *
        gy[None, :, None] *
        gx[None, None, :]
    ).astype(np.float32)


# =========================================================
# MODEL INFERENCE
# =========================================================
def run_model(model, patch,g_vol):
    """
    Runs inference for a single patch.
    """
    if g_vol is None:
        patch = torch.from_numpy(patch).unsqueeze(0).to(device)

        with torch.inference_mode():
            with torch.cuda.amp.autocast():
                pred = model(patch)
    else:
        patch = torch.from_numpy(patch).unsqueeze(0).to(device)
        with torch.inference_mode():
            with torch.cuda.amp.autocast():
                pred = model(patch, g_vol)

    return pred[0].cpu().numpy()


# =========================================================
# MAIN
# =========================================================
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--model_path",
                        default="/home/rishabh/Desktop/3D_sparse_sampling_inpainting/densenet_exps_new/best_model.pth")

    parser.add_argument("--volume",
                        default="/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c002_B_subvol_006_sparse5_interpolated.h5")

    parser.add_argument("--coords_path",
                        default="/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/patch_coordinates_test_128_overlap_25.json")

    parser.add_argument("--index", type=int, default=0)

    parser.add_argument("--with_global", action="store_true") # without this argument it is inference without globall information

    args = parser.parse_args()

    print(f"Device: {device}")


    # =====================================================
    # IDENTIFY VOLUME
    # =====================================================
    volume_path = Path(args.volume)
    volume_id = volume_path.stem
    volume_id = re.sub(r"_sparse\d+", "", volume_id)
    volume_id = volume_id.replace("_interpolated", "").replace("_full", "")

    print(f"Volume ID: {volume_id}")

    # =====================================================
    # PATHS
    # =====================================================
    volume_dir = volume_path.parent
    base_dir = volume_dir.parent 
    interp_path = volume_path
    full_path = base_dir / "full" / f"{volume_id}.h5"
    global_path = base_dir / "downsampled_256" / f"{volume_id}_sparse5_downsampled.h5"
    print(f"Interpolated: {interp_path}")
    print(f"Full GT:       {full_path}")
    print(f"Global: {global_path}")
    # =====================================================
    # LOAD FULL GROUND TRUTH VOLUME
    # =====================================================
    print(f"Loading GT volume from: {full_path}")

    with h5py.File(full_path, "r") as f_gt:
        if model_config["channels"] == "H":
            gt = f_gt["H"][:]   # shape: (Z, Y, X)

        elif model_config["channels"] == "E":
            gt = f_gt["E"][:]

        elif model_config["channels"] == "HE":
            gt_h = f_gt["H"][:]
            gt_e = f_gt["E"][:]
            gt = np.stack([gt_h, gt_e], axis=0)  # (2, Z, Y, X)

        else:
            raise ValueError("Invalid channels config")
    gt = gt.astype(np.float32)
    print(f"GT shape: {gt.shape}")
    # =====================================================
    # LOAD INTERPOLATION MODEL
    # =====================================================
    with h5py.File(interp_path, "r") as f_interp:
        if model_config["channels"] == "H":
            interp = f_interp["H"][:].astype(np.float32)

        elif model_config["channels"] == "E":
            interp = f_interp["E"][:].astype(np.float32)

        elif model_config["channels"] == "HE":
            h = f_interp["H"][:]
            e = f_interp["E"][:]
            interp = np.stack([h, e], axis=0).astype(np.float32)
    # =====================================================
    # LOAD PATCH METADATA
    # =====================================================
    with open(args.coords_path, "r") as f:
        meta = json.load(f)

    meta = [m for m in meta if m["volume_id"] == volume_id]

    if len(meta) == 0:
        raise ValueError(f"No patches found for volume {volume_id}")


    # =====================================================
    # LOAD MODEL
    # =====================================================
    print("Loading model...")
    path_parts = Path(args.model_path).parts

    if args.with_global:
        if "densenet_with_global_exps_new" not in path_parts:
            raise ValueError(
                f"model_path must be inside a 'densenet_with_global_exps_new' directory. "
                f"Got: {args.model_path}"
            )
        model = DenseNet_with_global(
        num_dense_blocks=model_config["num_dense_blocks"],
        num_layers_per_block=model_config["num_layers_per_block"],
        channels=model_config["channels"],
        number_of_channels=model_config["number_of_channels"],
        n_heads=model_config["n_heads"]
        ).to(device)
        print("Model: DenseNet_with_global")
    else:
        if "densenet_exps_new" not in path_parts:
            raise ValueError(
                f"model_path must be inside a 'densenet_exps_new' directory. "
                f"Got: {args.model_path}"
            )

        model = DenseNet(
            num_dense_blocks=model_config["num_dense_blocks"],
            num_layers_per_block=model_config["num_layers_per_block"],
            channels=model_config["channels"],
            number_of_channels=model_config["number_of_channels"],
            n_heads=model_config["n_heads"]
            ).to(device)    
        print("Model: DenseNet")
    
    ckpt = torch.load(args.model_path, map_location=device)
    model.load_state_dict(ckpt["ema_model"])
    model.eval()

    # =====================================================
    # LOAD DOWNSAMPLED GLOBAEL VOLUME 
    # =====================================================
    if args.with_global: 
        with h5py.File(global_path, "r", swmr=True, libver="latest") as f:

            if model_config["channels"] == "H":
                h = f["H"][:]
                confidence = f["confidence"][:]   

                g_vol = np.stack(
                    [h, confidence],
                    axis=0
                )
            elif model_config["channels"] == "E":
                e = f["E"][:]
                confidence = f["confidence"][:]   

                g_vol = np.stack(
                    [e, confidence],
                    axis=0
                )
            elif model_config["channels"] == "HE":

                h = f["H"][:]
                e = f["E"][:]

                confidence = f["confidence"][:]   

                g_vol = np.stack(
                    [h, e, confidence],
                    axis=0
                )
            g_vol = torch.from_numpy(g_vol.astype(np.float32)).unsqueeze(0).to(device)
    else:
        g_vol=None

    # =====================================================
    # DETERMINE FULL VOLUME SIZE
    # =====================================================
    max_x = max(m["start_coord"][2] + m["patch_size"][2] for m in meta)
    max_y = max(m["start_coord"][1] + m["patch_size"][1] for m in meta)
    max_z = max(m["start_coord"][0] + m["patch_size"][0] for m in meta)

    channels = model_config["channels"]
    out_ch = 2 if channels == "HE" else 1


    # =====================================================
    # ALLOCATION
    # =====================================================
    recon = np.zeros((out_ch, max_z, max_y, max_x), dtype=np.float32)
    weight = np.zeros((1, max_z, max_y, max_x), dtype=np.float32)


    # =====================================================
    # RECONSTRUCTION LOOP
    # =====================================================
    print(f"Reconstructing {len(meta)} patches...")

    dz, dy, dx = meta[0]["patch_size"]

    w = gaussian_3d(dz, dy, dx)

    if out_ch > 1:
        w_exp = np.repeat(w[None, ...], out_ch, axis=0)
    else:
        w_exp = w[None, ...]

    for item in tqdm(meta,total=len(meta), desc="Reconstructing volume", unit="patch"):

        z, y, x = item["start_coord"]
        dz, dy, dx = item["patch_size"]

        patch = interp[:, z:z+dz, y:y+dy, x:x+dx]
        pred = run_model(model, patch, g_vol)


        recon[:, z:z+dz, y:y+dy, x:x+dx] += pred * w_exp
        weight[:, z:z+dz, y:y+dy, x:x+dx] += w
    del interp
    # =====================================================
    # NORMALIZATION
    # =====================================================
    print("Normalizing final volume...")

    recon = recon / (weight + 1e-8)
    # =====================================================
    # ERROR MAP
    # =====================================================
    error= np.abs(gt-recon)
    if error.ndim == 4:     # HE
        error[0] /= (error[0].max() + 1e-8)
        error[1] /= (error[1].max() + 1e-8)
    else:
        error /= (error.max() + 1e-8)
    # =====================================================
    # VISUALIZATION
    # =====================================================
    print("Launching Napari...")

    viewer = napari.Viewer(ndisplay=3)
    viewer.dims.axis_labels = ["Z", "Y", "X"]
    voxel_size = (0.896, 0.896, 0.896)
    viewer.scale_bar.visible = True
    viewer.scale_bar.unit = "µm"

    # HE 
    if model_config["channels"] == "HE":
        viewer.add_image(
            gt[0],
            name="GT H",
            rendering="iso",
            colormap="blue",
            opacity=1,
            iso_threshold=0.2,
            scale=voxel_size
        )

        viewer.add_image(
            gt[1],
            name="GT E",
            rendering="iso",
            colormap="pink",
            opacity=1,
            iso_threshold=0.2,
            scale=voxel_size
        )

        # PREDICTION
        viewer.add_image(
            recon[0],
            name="Pred H",
            rendering="iso",
            colormap="blue",
            opacity=1,
            iso_threshold=0.2,
            scale=voxel_size
        )

        viewer.add_image(
            recon[1],
            name="Pred E",
            rendering="iso",
            colormap="pink",
            opacity=1,
            iso_threshold=0.2,
            scale=voxel_size
        )
        #error 
        viewer.add_image(
            error[0],
            name="Error H",
            rendering="iso",
            colormap="inferno",
            opacity=1,
            iso_threshold=0.2,
            scale=voxel_size
        )

        viewer.add_image(
            error[1],
            name="Error E",
            rendering="iso",
            colormap="inferno",
            opacity=1,
            iso_threshold=0.2,
            scale=voxel_size
        )
    elif model_config["channels"] == "H":
        viewer.add_image(
            gt,
            name="GT H",
            rendering="iso",
            colormap="blue",
            opacity=1,
            iso_threshold=0.2,
            scale=voxel_size
        )
        viewer.add_image(
            error[0],
            name="Error H",
            rendering="iso",
            colormap="inferno",
            opacity=1,
            iso_threshold=0.2,
            scale=voxel_size
        )
        viewer.add_image(
            recon[0],
            name="Pred H",
            rendering="iso",
            colormap="blue",
            opacity=1,
            iso_threshold=0.2,
            scale=voxel_size
        )
    elif model_config["channels"] == "E":
        viewer.add_image(
            gt,
            name="GT E",
            rendering="iso",
            colormap="pink",
            opacity=1,
            iso_threshold=0.2,
            scale=voxel_size
        )
        viewer.add_image(
            error[0],
            name="Error E",
            rendering="iso",
            colormap="inferno",
            opacity=1,
            iso_threshold=0.2,
            scale=voxel_size
        )
        viewer.add_image(
            recon[0],
            name="Pred E",
            rendering="iso",
            colormap="pink",
            opacity=1,
            iso_threshold=0.2,
            scale=voxel_size
        )
    else:
        raise ValueError("Invalid channel config")

    napari.run()


if __name__ == "__main__":
    main()

#python inference_densenet_visualize.py 
#python inference_densenet_visualize.py --with_global --model_path "/home/rishabh/Desktop/3D_sparse_sampling_inpainting/densenet_with_global_exps_new/best_model.pth"