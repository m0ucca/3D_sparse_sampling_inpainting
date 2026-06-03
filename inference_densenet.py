import torch
import numpy as np
import argparse
import h5py
import json
from pathlib import Path
import napari
import re
from src.model_densenet import DenseNet


# =========================================================
# CONFIG
# =========================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model_config = {
    "num_dense_blocks": 5,
    "num_layers_per_block": 5,
    "number_of_channels": 10,
    "channels": "HE"   # IMPORTANT: supports H, E, HE
}


# =========================================================
# LOAD PATCH
# =========================================================
def load_patch(path, x, y, z, dx, dy, dz, channels):
    """
    Loads a 3D patch from H5.
    Supports H, E, and HE.
    """

    with h5py.File(path, "r") as f:
        print("FULL FILE:", path)
        print("KEYS:", list(f.keys()))

        if channels == "H":
            data = f["H"][x:x+dx, y:y+dy, z:z+dz]


        elif channels == "E":
            data = f["E"][x:x+dx, y:y+dy, z:z+dz]

        elif channels == "HE":
            h = f["H"][x:x+dx, y:y+dy, z:z+dz]
            e = f["E"][x:x+dx, y:y+dy, z:z+dz]

            # STACK ONLY FOR MODEL INPUT (NOT FOR VISUALIZATION)
            data = np.stack([h, e], axis=0)

        else:
            raise ValueError("channels must be H, E, or HE")

    return data.astype(np.float32)


# =========================================================
# MODEL INFERENCE
# =========================================================
def run_model(model, patch):
    """
    Runs inference on a single patch.
    """

    model.eval()

    patch = torch.from_numpy(patch).unsqueeze(0).to(device)

    with torch.no_grad():
        with torch.cuda.amp.autocast():
            pred = model(patch)

    return pred[0].cpu().numpy()


# =========================================================
# MAIN
# =========================================================
def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="/home/rishabh/Desktop/3D_sparse_sampling_inpainting/densenet_exps_new/model_step4000.pth")
    parser.add_argument("--volume", default="/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c002_B_subvol_006_sparse5_interpolated.h5")
    parser.add_argument("--coords_path", default="/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/patch_coordinates_test_64.json")
    parser.add_argument("--index", type=int, default=400)

    args = parser.parse_args()

    print(f"Device: {device}")

    # =====================================================
    # GET VOLUME ID FROM PATH
    # =====================================================
    volume_path = Path(args.volume)
    volume_id = Path(volume_path).stem
    volume_id = re.sub(r"_sparse\d+", "", volume_id)
    volume_id = volume_id.replace("_interpolated", "").replace("_full", "")

    print(f"Detected volume_id: {volume_id}")

    # =====================================================
    # LOAD + FILTER COORDS
    # =====================================================
    with open(args.coords_path, "r") as f:
        meta = json.load(f)

    meta = [m for m in meta if m["volume_id"] == volume_id]

    if len(meta) == 0:
        raise ValueError(f"No patches found for volume {volume_id}")

    # =====================================================
    # SELECT PATCH
    # =====================================================
    item = meta[args.index]

    x, y, z = item["start_coord"]
    dx, dy, dz = item["patch_size"]

    print(f"Using patch {args.index} from volume {volume_id}")

    # =====================================================
    # PATHS
    # =====================================================
    # =====================================================
    # INPUT VOLUME (interpolated file)
    # =====================================================

    volume_dir = volume_path.parent
    volume_name = volume_path.stem

    # =====================================================
    # ROOT DATA FOLDER
    # =====================================================
    base_dir = volume_dir.parent   # test/

    # =====================================================
    # CORRECT PATHS
    # =====================================================
    interp_path = volume_path  # already given full file

    full_path = base_dir / "full" / f"{volume_id}.h5"

    print(f"Interpolated: {interp_path}")
    print(f"Full GT:       {full_path}")

    # =====================================================
    # LOAD DATA
    # =====================================================
    gt  = load_patch(full_path,   x, y, z, dx, dy, dz, model_config["channels"])

    inp = load_patch(interp_path, x, y, z, dx, dy, dz, model_config["channels"])

    # =====================================================
    # LOAD MODEL
    # =====================================================
    print("Loading model...")

    model = DenseNet(
        num_dense_blocks=model_config["num_dense_blocks"],
        num_layers_per_block=model_config["num_layers_per_block"],
        channels=model_config["channels"],
        number_of_channels=model_config["number_of_channels"]
    ).to(device)

    ckpt = torch.load(args.model_path, map_location=device)
    model.load_state_dict(ckpt["ema_model"])
    model.eval()

    # =====================================================
    # INFERENCE
    # =====================================================
    print("Running inference...")
    pred = run_model(model, inp)

    # =====================================================
    # VISUALIZATION (NAPARI ISO RENDERING)
    # =====================================================
    print("Launching Napari...")

    viewer = napari.Viewer(ndisplay=3)

    # HE 
    if model_config["channels"] == "HE":
        viewer.add_image(
            gt[0],
            name="GT H",
            rendering="iso",
            colormap="blue",
            opacity=0.3,
            iso_threshold=0.2
        )

        viewer.add_image(
            gt[1],
            name="GT E",
            rendering="iso",
            colormap="pink",
            opacity=0.3,
            iso_threshold=0.2
        )

        # PREDICTION
        viewer.add_image(
            pred[0],
            name="Pred H",
            rendering="iso",
            colormap="blue",
            opacity=0.6,
            iso_threshold=0.2
        )

        viewer.add_image(
            pred[1],
            name="Pred E",
            rendering="iso",
            colormap="pink",
            opacity=0.6,
            iso_threshold=0.2
        )
    elif model_config["channels"] == "H":
        viewer.add_image(
            gt[0],
            name="GT H",
            rendering="iso",
            colormap="blue",
            opacity=0.6,
            iso_threshold=0.2
        )
        viewer.add_image(
            pred[0],
            name="Pred H",
            rendering="iso",
            colormap="blue",
            opacity=0.6,
            iso_threshold=0.2
        )
    elif model_config["channels"] == "E":
        viewer.add_image(
            gt[0],
            name="GT E",
            rendering="iso",
            colormap="pink",
            opacity=0.6,
            iso_threshold=0.2
        )
        viewer.add_image(
            pred[0],
            name="Pred E",
            rendering="iso",
            colormap="pink",
            opacity=0.6,
            iso_threshold=0.2
        )
    else:
        raise ValueError("Invalid channel config")

    napari.run()


if __name__ == "__main__":
    main()