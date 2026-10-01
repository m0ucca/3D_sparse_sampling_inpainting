import os

os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "1"
os.environ["TORCH_DISTRIBUTED_DEBUG"] = "DETAIL"
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"
import datetime
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from dataloader_anti_degradation import load_and_process_data
from monai.losses import SSIMLoss
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from tqdm import tqdm

import wandb

from ..src.ema import EMA
from ..src.model_densenet import DenseNet_with_global

# Enable CuDNN benchmark for speed boost on fixed input sizes
torch.backends.cudnn.benchmark = True
# Fix for OpenMP error on some systems
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


# ---- CONFIGURATION ----
config = {
    "data_root": "/home/rishabh/Desktop/future_work_data/only_degradation/c002_B_subvol_006_simulation_results_no_sparse.h5",
    "batch_size": 1,
    "num_dense_blocks": 5,
    "num_layers_per_block": 5,
    "number_of_channels": 10,  # number of channels in DenseNet
    "save_dir": "./densenet_with_global_anti_degradation",
    "learning_rate": 2e-4,
    "accum_steps": 2,
    "channels": "HE",  # or "H" or "HE" # what channels to use of LSFM images
    "n_heads": 4,
    "max_steps": 150000,  # max micro steps, loss update only every accum steps
    "val_interval": 500,  # countet in global steps
    "save_interval": 1000,  # countet in global steps
    "num_val_batches": 1,
    "alpha": 0.95,  # balance between losses
    "halo": (30, 26, 26),  # z,y,x
}


# ---- DDP setup ----
def setup_ddp():
    """Initialized Distributed Data Parallel Environment"""
    dist.init_process_group(backend="nccl", timeout=datetime.timedelta(seconds=7200))
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    # set seeds so that each gpu has differebt seeds and random choise in dataloader draws different patches
    seed = 42 + local_rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    return local_rank


def cleanup_ddp():
    dist.destroy_process_group()


# ---- EARLY STOPPING CLASS ----
class EarlyStopping:
    def __init__(self, patience=15, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0
        self.stop = False

    def step(self, val_loss):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return True  # Verbesserung
        else:
            self.counter += 1

        if self.counter >= self.patience:
            self.stop = True

        return False


# ---- DEGRADATION CLASS----


class DepthDependentRedegradation(nn.Module):
    """
    Differentiable, depth-dependent optical blur ("re-degradation").

    Re-applies ONLY the optical PSF blur (no Poisson/camera noise, no Z
    sub-sampling) to the network's predicted sharp volume, so it can be
    compared against the real degraded input for self-supervised training.
    Mirrors `apply_optical_blur()` from the offline simulation script, but
    implemented with grouped 2D convolutions so it stays differentiable and
    runs on GPU.
    """

    def __init__(self, psfs, depths):
        super().__init__()
        # psfs   : (num_depth_bins, pz, ky, kx) - normalized XY kernel stack per depth bin
        # depths : (num_depth_bins,)            - global z-coordinate (voxels) of each bin
        psfs = torch.as_tensor(psfs, dtype=torch.float32)
        depths = torch.as_tensor(depths, dtype=torch.float32)

        # buffers -> follow .to(device)/.half() automatically, not trained
        self.register_buffer("psfs", psfs)
        self.register_buffer("depths", depths)

        self.num_depths, self.pz, self.ky, self.kx = psfs.shape
        self.half_pz = self.pz // 2

    def forward(self, pred, global_z_start, halo_z, halo_y, halo_x):
        B, C, Z, Y, X = pred.shape
        z0, z1 = halo_z, Z - halo_z
        out_z = z1 - z0

        # how far a kernel tap reaches "before"/"after" a given output pixel
        # (matches PyTorch's own asymmetric same-padding split for even kernels)
        ry0, ry1 = (self.ky - 1) // 2, self.ky // 2
        rx0, rx1 = (self.kx - 1) // 2, self.kx // 2

        crop_y0, crop_y1 = halo_y, Y - halo_y
        crop_x0, crop_x1 = halo_x, X - halo_x

        # only touch this sub-window of the input instead of the full plane
        win_y0, win_y1 = max(0, crop_y0 - ry0), min(Y, crop_y1 + ry1)
        win_x0, win_x1 = max(0, crop_x0 - rx0), min(X, crop_x1 + rx1)

        # deficit if halo < kernel reach -> zero-padding, exactly what "same"+crop did too
        pad_y0, pad_y1 = max(0, ry0 - crop_y0), max(0, ry1 - (Y - crop_y1))
        pad_x0, pad_x1 = max(0, rx0 - crop_x0), max(0, rx1 - (X - crop_x1))

        redegraded = pred.new_zeros((B, C, out_z, crop_y1 - crop_y0, crop_x1 - crop_x0))

        for b in range(B):
            local_z = torch.arange(Z, device=pred.device, dtype=self.depths.dtype)
            abs_z = local_z + global_z_start[b].to(self.depths.dtype)
            depth_idx = (abs_z[:, None] - self.depths[None, :]).abs().argmin(dim=1)

            for t in range(self.pz):
                shift = t - self.half_pz
                src_z = torch.arange(Z, device=pred.device)
                dst_z = src_z + shift
                keep = (dst_z >= z0) & (dst_z < z1)
                if not torch.any(keep):
                    continue

                src_idx = src_z[keep]
                dst_idx = dst_z[keep] - z0
                n = src_idx.numel()

                kernel = self.psfs[depth_idx[src_idx], t].flip([-2, -1])
                weight = (
                    kernel.unsqueeze(0)
                    .repeat(C, 1, 1, 1)
                    .reshape(C * n, 1, self.ky, self.kx)
                )
                weight = weight.to(pred.dtype)

                # slice only the small window, not the full Y,X plane
                planes = pred[b, :, src_idx, win_y0:win_y1, win_x0:win_x1]
                if pad_y0 or pad_y1 or pad_x0 or pad_x1:
                    planes = F.pad(planes, (pad_x0, pad_x1, pad_y0, pad_y1))
                planes = planes.reshape(1, C * n, planes.shape[-2], planes.shape[-1])

                blurred = F.conv2d(
                    planes, weight, padding=0, groups=C * n
                )  # valid conv -> exact crop size
                blurred = blurred.reshape(C, n, blurred.shape[-2], blurred.shape[-1])

                redegraded[b, :, dst_idx, :, :] += blurred

        return redegraded


# ---- TRAIN FUNCTION ----
def train():

    # DDP Setup
    local_rank = setup_ddp()
    is_main_process = local_rank == 0  # only rank 0 loggt/saves

    device = torch.device(f"cuda:{local_rank}")
    torch.backends.cudnn.benchmark = True

    if is_main_process:
        print(f"Training on 2 RTX 3090 GPUs via DDP.")
        os.makedirs(config["save_dir"], exist_ok=True)
        wandb.init(
            project="3D_sparse_sampling_inpainting",
            job_type="training_anti_degradation",
            config=config,
        )

    # Prepare Data
    train_loader, val_loader, _, _ = load_and_process_data(
        data_root=config["data_root"],
        batch_size=config["batch_size"],
        mode="dense_global",
        channels=config["channels"],
        total_training_steps=config["max_steps"],
        resume_step=0,
    )

    early_stopping = EarlyStopping(patience=10, min_delta=1e-5)

    model = DenseNet_with_global(
        num_dense_blocks=config["num_dense_blocks"],
        num_layers_per_block=config["num_layers_per_block"],
        channels=config["channels"],
        number_of_channels=config["number_of_channels"],
        n_heads=config["n_heads"],
    ).to(device)
    if is_main_process:
        num_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        print(f"Parameters: {num_params:,}")
        print(f"Trainable:  {trainable_params:,}")
        print(f"In Millions: {num_params/1e6:.2f} M")
    model = DDP(model, device_ids=[local_rank], output_device=local_rank)
    # decay=0.999 means we average over roughly the last 1000 steps
    ema = EMA(model.module, decay=0.999)

    optimizer = optim.AdamW(model.parameters(), lr=config["learning_rate"])
    train_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer=optimizer,
        T_max=config["max_steps"] // config["accum_steps"],
        eta_min=1e-7,
    )

    l1_loss = nn.L1Loss()
    ssim_loss = SSIMLoss(spatial_dims=3, data_range=1.0)
    alpha = config["alpha"]

    scaler = torch.amp.GradScaler("cuda")
    # ---- Redegradation SETUP ----
    psfs = np.load("depth_dependent_psfs.npy")

    with open("psf_params.json", "r") as f:
        psf_params = json.load(f)

    depths = np.array(psf_params["depths"], dtype=np.float32)

    redegrader = DepthDependentRedegradation(psfs=psfs, depths=depths).to(device)

    # ---- THE TRAINING LOOP ----
    train_iter = iter(train_loader)
    global_step = 0  # steps with loss updates
    step = 0  # microsteps that uses accumulisation
    last_val_step = -1  # needed to make sure that validatio isnt calced mutliple times
    last_check_step = (
        -1
    )  # needed to make sure that checking point isnt calced mutliple times
    running_loss = 0.0
    accum_steps = config["accum_steps"]
    halo_z, halo_y, halo_x = config["halo"]

    model.train()

    pbar = tqdm(
        total=config["max_steps"] // accum_steps,
        desc="Training",
        disable=not is_main_process,
    )

    while step < config["max_steps"]:

        try:
            batch = next(train_iter)

        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        degraded_input = batch[0].to(device)
        gVol = batch[1].to(device)
        global_z_start = batch[2].to(device)

        with torch.amp.autocast("cuda"):
            pred_sharp = model(degraded_input, gVol)
            # Forward degradation model
            redegraded = redegrader(
                pred_sharp, global_z_start, halo_z, halo_y, halo_x
            )  # redegraded smaller because of halo
            degraded_target = degraded_input[
                :, :, halo_z:-halo_z, halo_y:-halo_y, halo_x:-halo_x
            ]
            l1 = l1_loss(redegraded, degraded_target)
        ssim = ssim_loss(redegraded.float(), degraded_target.float())  # outside AMP
        raw_loss = alpha * l1 + (1 - alpha) * ssim
        loss = raw_loss / accum_steps
        scaler.scale(loss).backward()

        # update only accumulting steps (global steps)
        if (step + 1) % accum_steps == 0:
            scaler.unscale_(optimizer)

            # CHECK GRADIENTS
            total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if torch.isfinite(total_norm):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                ema.update(model.module)
                train_scheduler.step()
            else:
                print("Skipped optimizer step due to NaN/Inf grads")
                optimizer.zero_grad()
                scaler.update()

        # reduce loss for logging (average of both GPUs)
        loss_reduced = raw_loss.detach().clone()
        dist.all_reduce(loss_reduced, op=dist.ReduceOp.SUM)
        loss_reduced = loss_reduced.item() / dist.get_world_size()

        running_loss += loss_reduced

        step += 1

        # ------------------
        # OPTIMIZER STEP + LOGGING (only every accum steps)
        # ------------------
        if step % accum_steps == 0:
            global_step += 1
            # true average loss over accum steps
            avg_loss = running_loss / accum_steps

            if is_main_process:
                pbar.set_postfix(loss=avg_loss)
                pbar.update(1)
                wandb.log(
                    {
                        "train/loss": avg_loss,
                        "lr": train_scheduler.get_last_lr()[0],
                        "step": global_step,
                    }
                )

            running_loss = 0.0

        # ------------------
        # VALIDATION
        # ------------------
        if (
            global_step > 0
            and global_step % config["val_interval"] == 0
            and global_step != last_val_step
        ):

            last_val_step = global_step

            dist.barrier()  # synchronize all processes before validation

            model.eval()

            if is_main_process:
                raw_model_state = {
                    k: v.cpu().clone() for k, v in model.module.state_dict().items()
                }
            # Apply EMA weights on ALL GPUs (important for correct evaluation)
            ema.apply_shadow(model.module)

            val_losses = []
            val_iter = iter(val_loader)

            val_range = range(config["num_val_batches"])

            # create progressbar for validation
            if is_main_process:
                val_range = tqdm(
                    val_range,
                    desc="Validation",
                    leave=False,  # removes bar after validation
                )

            with torch.no_grad():

                for i in val_range:

                    # Split validation across GPUs
                    # Each GPU processes different batches

                    try:
                        val_batch = next(val_iter)
                    except StopIteration:
                        val_iter = iter(val_loader)
                        val_batch = next(val_iter)
                    val_degraded_input = val_batch[0].to(device)
                    val_gVol = val_batch[1].to(device)
                    val_global_z_start = val_batch[2].to(device)

                    with torch.amp.autocast("cuda"):
                        val_pred_sharp = model(val_degraded_input, val_gVol)
                        val_redegraded = redegrader(
                            val_pred_sharp, val_global_z_start, halo_z, halo_y, halo_x
                        )  # redegraded smaller because of halo
                        val_degraded_target = val_degraded_input[
                            :, :, halo_z:-halo_z, halo_y:-halo_y, halo_x:-halo_x
                        ]
                        val_l1 = l1_loss(val_redegraded, val_degraded_target)

                    val_ssim = ssim_loss(
                        val_redegraded.float(), val_degraded_target.float()
                    )
                    val_loss = alpha * val_l1 + (1 - alpha) * val_ssim

                    val_losses.append(val_loss.item())

            # Reduce validation loss across GPUs
            local_val = torch.tensor(
                np.mean(val_losses) if len(val_losses) > 0 else 0.0, device=device
            )

            dist.all_reduce(local_val, op=dist.ReduceOp.SUM)

            avg_val = local_val.item() / dist.get_world_size()

            # -----------------------------
            # Logging + Early Stopping (rank 0 only)
            # -----------------------------
            if is_main_process:

                wandb.log({"val/loss": avg_val, "step": global_step})

                print(f"Step {global_step} | Val Loss (EMA): {avg_val:.6f}")

                is_best = early_stopping.step(avg_val)
                if is_best:
                    save_path = f"{config['save_dir']}/best_model.pth"

                    torch.save(
                        {
                            "step": global_step,
                            "best_val_loss": avg_val,
                            "model": raw_model_state,
                            "ema_model": ema.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "scheduler": train_scheduler.state_dict(),
                        },
                        save_path,
                    )

                    print(f"New best model saved at step {global_step}")

            # Restore original model weights (ALL GPUs)
            ema.restore(model.module)

            model.train()

            # Broadcast stop signal from rank 0
            stop_training = early_stopping.stop if is_main_process else False

            stop_flag = torch.tensor(int(stop_training), device=device)

            dist.broadcast(stop_flag, src=0)

            dist.barrier()

            if stop_flag.item() == 1:

                if is_main_process:
                    print("Early stopping triggered.")
                    pbar.close()
                    wandb.finish()

                cleanup_ddp()
                return

        # ------------------
        # CHECKPOINT
        # ------------------
        if (
            global_step > 0
            and global_step % config["save_interval"] == 0
            and is_main_process
            and global_step != last_check_step
        ):  # is true with global_step = 0
            last_check_step = global_step
            checkpoint_model_state = {
                k: v.cpu().clone() for k, v in model.module.state_dict().items()
            }
            ema.apply_shadow(model.module)
            save_path = f"{config['save_dir']}/model_step{global_step}.pth"
            torch.save(
                {
                    "step": global_step,
                    "model": checkpoint_model_state,
                    "ema_model": ema.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": train_scheduler.state_dict(),
                },
                save_path,
            )
            ema.restore(model.module)
    # Final Safe
    if is_main_process:
        final_model_state = {
            k: v.cpu().clone() for k, v in model.module.state_dict().items()
        }
        pbar.close()
        save_path = f"{config['save_dir']}/model_final.pth"
        torch.save(
            {
                "step": global_step,
                "model": final_model_state,
                "ema_model": ema.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": train_scheduler.state_dict(),
            },
            save_path,
        )
        print("Saved final model. Training finished.")
        wandb.finish()

    cleanup_ddp()


if __name__ == "__main__":
    train()


# run with tmux:
# tmux
# torchrun --nproc_per_node=2 train_anti_degradation.py

# add the end pkill -f wandb if used tmux
