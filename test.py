import numpy as np
import torch
import torch.nn.functional as F
import h5py
import json

# ============================================================
# PATHS
# ============================================================

GT_PATH = (
    "/media/rishabh/SSD_1/Data_Pathology_3D/"
    "subvolumes/test/full/c002_B_subvol_006.h5"
)

DEGRADED_PATH = (
    "/home/rishabh/Desktop/future_work_data/"
    "only_degradation/"
    "c002_B_subvol_006_simulation_results_no_sparse.h5"
)

PSF_PATH = "depth_dependent_psfs.npy"
PSF_PARAMS_PATH = "psf_params.json"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

halo_z, halo_y, halo_x = 30, 26, 26


# ============================================================
# REDEGRADER
# ============================================================

class DepthDependentRedegradation(torch.nn.Module):

    def __init__(self, psfs, depths):
        super().__init__()

        psfs = torch.as_tensor(psfs, dtype=torch.float32)
        depths = torch.as_tensor(depths, dtype=torch.float32)

        self.register_buffer("psfs", psfs)
        self.register_buffer("depths", depths)

        self.num_depths, self.pz, self.ky, self.kx = psfs.shape
        self.half_pz = self.pz // 2


    def forward(self, pred, global_z_start, halo_z, halo_y, halo_x):

        B, C, Z, Y, X = pred.shape

        z0, z1 = halo_z, Z - halo_z
        out_z = z1 - z0

        ry0, ry1 = (self.ky - 1) // 2, self.ky // 2
        rx0, rx1 = (self.kx - 1) // 2, self.kx // 2

        crop_y0, crop_y1 = halo_y, Y - halo_y
        crop_x0, crop_x1 = halo_x, X - halo_x

        win_y0 = max(0, crop_y0 - ry0)
        win_y1 = min(Y, crop_y1 + ry1)

        win_x0 = max(0, crop_x0 - rx0)
        win_x1 = min(X, crop_x1 + rx1)

        pad_y0 = max(0, ry0 - crop_y0)
        pad_y1 = max(0, ry1 - (Y - crop_y1))

        pad_x0 = max(0, rx0 - crop_x0)
        pad_x1 = max(0, rx1 - (X - crop_x1))

        redegraded = pred.new_zeros(
            (
                B,
                C,
                out_z,
                crop_y1 - crop_y0,
                crop_x1 - crop_x0
            )
        )

        for b in range(B):

            local_z = torch.arange(
                Z,
                device=pred.device,
                dtype=self.depths.dtype
            )

            abs_z = (
                local_z +
                global_z_start[b].to(self.depths.dtype)
            )

            depth_idx = (
                abs_z[:, None] -
                self.depths[None, :]
            ).abs().argmin(dim=1)

            for t in range(self.pz):

                shift = t - self.half_pz

                src_z = torch.arange(
                    Z,
                    device=pred.device
                )

                dst_z = src_z + shift

                keep = (
                    (dst_z >= z0) &
                    (dst_z < z1)
                )

                if not torch.any(keep):
                    continue

                src_idx = src_z[keep]
                dst_idx = dst_z[keep]

                dst_idx = dst_idx - z0

                n = src_idx.numel()

                kernel = (
                    self.psfs[depth_idx[src_idx], t]
                    .flip([-2, -1])
                )

                weight = (
                    kernel
                    .unsqueeze(0)
                    .repeat(C, 1, 1, 1)
                    .reshape(
                        C * n,
                        1,
                        self.ky,
                        self.kx
                    )
                )

                weight = weight.to(pred.dtype)

                planes = pred[
                    b,
                    :,
                    src_idx,
                    win_y0:win_y1,
                    win_x0:win_x1
                ]

                if pad_y0 or pad_y1 or pad_x0 or pad_x1:

                    planes = F.pad(
                        planes,
                        (
                            pad_x0,
                            pad_x1,
                            pad_y0,
                            pad_y1
                        )
                    )

                planes = planes.reshape(
                    1,
                    C * n,
                    planes.shape[-2],
                    planes.shape[-1]
                )

                blurred = F.conv2d(
                    planes,
                    weight,
                    padding=0,
                    groups=C * n
                )

                blurred = blurred.reshape(
                    C,
                    n,
                    blurred.shape[-2],
                    blurred.shape[-1]
                )

                redegraded[
                    b,
                    :,
                    dst_idx,
                    :,
                    :
                ] += blurred

        return redegraded


# ============================================================
# LOAD DATA
# ============================================================

print("Loading GT...")

with h5py.File(GT_PATH, "r") as f:

    gt_h = f["H"][:].astype(np.float32)
    gt_e = f["E"][:].astype(np.float32)

gt = np.stack([gt_h, gt_e], axis=0)


print("Loading degraded input...")

with h5py.File(DEGRADED_PATH, "r") as f:

    degraded_h = f["H"][:].astype(np.float32)
    degraded_e = f["E"][:].astype(np.float32)

degraded = np.stack(
    [degraded_h, degraded_e],
    axis=0
)


print("GT shape:", gt.shape)
print("Degraded shape:", degraded.shape)


# ============================================================
# LOAD PSF
# ============================================================

psfs = np.load(PSF_PATH)

with open(PSF_PARAMS_PATH, "r") as f:
    psf_params = json.load(f)

depths = np.array(
    psf_params["depths"],
    dtype=np.float32
)

redegrader = DepthDependentRedegradation(
    psfs,
    depths
).to(device)


# ============================================================
# IMPORTANT:
# TEST ONLY ONE PATCH FIRST
# ============================================================

PATCH_Z = 128
PATCH_Y = 128
PATCH_X = 128

# Start coordinates
z_start = 500
y_start = 200
x_start = 200


gt_patch = gt[
    :,
    z_start:z_start + PATCH_Z,
    y_start:y_start + PATCH_Y,
    x_start:x_start + PATCH_X
]

degraded_patch = degraded[
    :,
    z_start:z_start + PATCH_Z,
    y_start:y_start + PATCH_Y,
    x_start:x_start + PATCH_X
]


gt_tensor = (
    torch.from_numpy(gt_patch)
    .unsqueeze(0)
    .to(device)
)

degraded_tensor = (
    torch.from_numpy(degraded_patch)
    .unsqueeze(0)
    .to(device)
)


global_z_start = torch.tensor(
    [z_start],
    dtype=torch.float32,
    device=device
)


# ============================================================
# APPLY REDEGRADER
# ============================================================

print("\nRunning GT → redegrader...")

with torch.no_grad():

    redegraded = redegrader(
        gt_tensor,
        global_z_start,
        halo_z,
        halo_y,
        halo_x
    )


# Same crop as training
degraded_target = degraded_tensor[
    :,
    :,
    halo_z:-halo_z,
    halo_y:-halo_y,
    halo_x:-halo_x
]


print("Redegraded shape:", redegraded.shape)
print("Target shape:", degraded_target.shape)


# ============================================================
# METRICS
# ============================================================

l1 = torch.mean(
    torch.abs(redegraded - degraded_target)
)

mse = torch.mean(
    (redegraded - degraded_target) ** 2
)

psnr = 10 * torch.log10(
    1.0 / (mse + 1e-10)
)


print("\n===================================")
print("GT → Redegrader vs Degraded Input")
print("===================================")

print(f"L1:   {l1.item():.6f}")
print(f"MSE:  {mse.item():.6f}")
print(f"PSNR: {psnr.item():.2f} dB")



print("\nSaved:")
print("debug_redegraded.npy")
print("debug_degraded_target.npy")