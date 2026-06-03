import torch
import numpy as np
import argparse
import h5py
import json
from pathlib import Path
import napari
import re
from types import SimpleNamespace
from src.model_repaint import Diff
from src.gaussian_diffusion_repaint import (GaussianDiffusion,get_named_beta_schedule,ModelMeanType,ModelVarType,LossType)

# =========================================================
# CONFIG
# =========================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model_config = {
    "channels": "E",   # IMPORTANT: now supports H, E, HE
    "image_size":64,
    "model_channels":64,
    "num_res_blocks":2,
    "dropout":0,
    "channel_mult":(1, 2, 3, 4),
    "use_scale_shift_norm": True,
    "diffusion_steps":1000
}
conf = SimpleNamespace(
    inpa_inj_sched_prev=True,
    inpa_inj_sched_prev_cumnoise=False,
    schedule_jump_params={
    "t_T": 250,
    "n_sample": 1,
    "jump_length": 10,
    "jump_n_sample": 10
},
    inpa_inj_time_shift=1,
    debug=SimpleNamespace(num_timesteps=0)
)
# =========================================================
# CALCULATE MASK
# =========================================================
def create_mask(z_start, depth, height, width, channels, stride=5):

    mask = np.zeros((channels, depth, height, width), dtype=np.float32)

    for local_z in range(depth):

        global_z = z_start + local_z

        if global_z % stride == 0:
            mask[:, local_z, :, :] = 1.0

    return mask
# =========================================================
# LOAD PATCH
# =========================================================
def load_patch(path, x, y, z, dx, dy, dz, channels):
    """
    Loads a 3D patch from H5.
    Supports H, E, and HE.
    """

    with h5py.File(path, "r") as f:

        if channels == "H":
            data = f["H"][x:x+dx, y:y+dy, z:z+dz]
            data = data[None, ...]

        elif channels == "E":
            data = f["E"][x:x+dx, y:y+dy, z:z+dz]
            data = data[None, ...]

        elif channels == "HE":
            h = f["H"][x:x+dx, y:y+dy, z:z+dz]
            e = f["E"][x:x+dx, y:y+dy, z:z+dz]

            # STACK ONLY FOR MODEL INPUT (NOT FOR VISUALIZATION)
            data = np.stack([h, e], axis=0)

        else:
            raise ValueError("channels must be H, E, or HE")

    return data.astype(np.float32)


# =========================================================
# MAIN
# =========================================================
def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="densenet_exps_new/model_final.pth")
    parser.add_argument("--volume", default="/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/sparse/c002_B_subvol_006_sparse5.h5")
    parser.add_argument("--coords_path", default="/media/rishabh/8750e5f0-bb20-4166-a89f-b35438027078/Data_Pathology_3D/subvolumes/test/patch_coordinates_test_64.json")
    parser.add_argument("--index", type=int, default=200)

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

    volume_id = volume_name.replace("_interpolated", "").replace("_full", "")

    # =====================================================
    # ROOT DATA FOLDER
    # =====================================================
    base_dir = volume_dir.parent   # test/

    # =====================================================
    # CORRECT PATHS
    # =====================================================
    sparse_path = volume_path  # already given full file

    full_path = base_dir / "full" / f"{volume_id}.h5"

    print(f"Interpolated: {sparse_path}")
    print(f"Full GT:       {full_path}")

    # =====================================================
    # LOAD DATA
    # =====================================================
    sparse = load_patch(sparse_path, x, y, z, dx, dy, dz, model_config["channels"])
    gt  = load_patch(full_path,   x, y, z, dx, dy, dz, model_config["channels"])
    patch_tensor = torch.from_numpy(sparse).unsqueeze(0).to(device)
    # [0,1] -> [-1,1]
    patch_tensor = patch_tensor * 2.0 - 1.0
    C, D, H, W = sparse.shape

    mask = create_mask(
        z_start=z,
        depth=D,
        height=H,
        width=W,
        channels=C,
        stride=5
    )

    mask_tensor = torch.from_numpy(mask).unsqueeze(0).to(device)
    # =====================================================
    # LOAD MODEL
    # =====================================================
    print("Loading model...")

    model = Diff(
        image_size=model_config["image_size"],
        channels=model_config["channels"],
        model_channels=model_config["model_channels"],
        num_res_blocks=model_config["num_res_blocks"],
        dropout=model_config["dropout"],
        channel_mult=model_config["channel_mult"],
        conv_resample=True,
        dims=3,
        use_checkpoint=False,
        use_fp16=False,
        use_scale_shift_norm=model_config["use_scale_shift_norm"],
        resblock_updown=False,
        diffusion_steps=model_config["diffusion_steps"],
    ).to(device)

    ckpt = torch.load(args.model_path, map_location=device)
    model.load_state_dict(ckpt["ema_model"])
    model.eval()
    # =====================================================
    # CREATE DIFFUSION
    # =====================================================
    betas = get_named_beta_schedule(
        "linear",
        model_config["diffusion_steps"],
        use_scale=True
    )

    diffusion = GaussianDiffusion(
        betas=betas,
        model_mean_type=ModelMeanType.EPSILON,
        model_var_type=ModelVarType.LEARNED, #or FIXED_SMALL
        loss_type=LossType.MSE,
        conf=conf
    )
    # =====================================================
    # INFERENCE
    # =====================================================
    print("Running inference...")
    result = diffusion.p_sample_loop(
        model,
        shape=patch_tensor.shape,
        model_kwargs={
            "gt": patch_tensor,
            "gt_keep_mask": mask_tensor
        },
        device=device,
        progress=True,
        return_all=False,
        conf=conf
    )

    pred = result.detach().cpu().numpy()
    pred = pred[0]   # removes batch dim
    # [-1,1] -> [0,1]
    pred = (pred + 1.0) / 2.0
    pred = np.clip(pred, 0, 1)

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