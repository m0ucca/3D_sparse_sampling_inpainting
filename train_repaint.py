"""
Train a 3D diffusion model for sparse-slice H&E inpainting.

Main stages:
    - Initialize distributed training across multiple GPUs.
    - Load sparse H&E training and validation patches.
    - Train a 3D RePaint diffusion model with the configured noise schedule.
    - Apply mixed precision, gradient accumulation, EMA, and cosine scheduling.
    - Validate periodically using EMA model weights.
    - Save the best, periodic, and final model checkpoints.

Input:
    - H&E mousebrain HDF5 subvolumes configured through `data_root`.
    - Sparse training and validation patches provided by the data loader.

Output:
    - Best, periodic, and final diffusion model checkpoints in `save_dir`.
    - Training and validation metrics logged to Weights & Biases.

Usage:
    torchrun --nproc_per_node=2 train_repaint.py
"""

import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

import wandb
from src.dataloader import load_and_process_data
from src.ema import EMA
from src.gaussian_diffusion import (
    GaussianDiffusion,
    LossType,
    ModelMeanType,
    ModelVarType,
    get_named_beta_schedule,
)
from src.model_repaint import Diff

# Enable CuDNN benchmark for fixed input sizes.
torch.backends.cudnn.benchmark = True
# Allow execution on systems with conflicting OpenMP libraries.
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
# DDP Imports
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

# ============================================================
# DISTRIBUTED TRAINING
# ============================================================


def setup_ddp():
    """Initialize the distributed training environment."""

    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)

    # Use different random seeds on each GPU so data sampling differs across ranks.
    seed = 42 + local_rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    return local_rank


def cleanup_ddp():
    """Destroy the distributed training process group."""

    dist.destroy_process_group()


# ============================================================
# CONFIGURATION
# ============================================================


config = {
    "data_root": "/media/rishabh/8750e5f0-bb20-4166-a89f-b35438027078/Data_Pathology_3D/subvolumes",
    "batch_size": 1,
    "save_dir": "./diff_exps_new",
    "learning_rate": 1e-4,
    "accum_steps": 8,
    "channels": "HE",  # H&E input channels; alternatively "H" or "E".
    "max_steps": 600000,
    "val_interval": 500,
    "save_interval": 5000,
    "image_size": 128,
    "model_channels": 32,
    "num_res_blocks": 2,
    "dropout": 0,
    "channel_mult": (1, 1, 2, 3, 4),
    "use_scale_shift_norm": True,
    "diffusion_steps": 1000,
    "num_val_batches": 1000,
    "num_heads": 8,
}


# ============================================================
# EARLY STOPPING
# ============================================================


class EarlyStopping:
    """Track validation loss and trigger training termination after stagnation."""

    def __init__(self, patience=15, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0
        self.stop = False

    def step(self, val_loss):
        """Update the stopping state using the current validation loss."""

        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return True  # Detect Improvement
        else:
            self.counter += 1

        if self.counter >= self.patience:
            self.stop = True

        return False


# ============================================================
# TRAINING
# ============================================================


def train():
    """Run distributed training, validation, and checkpointing."""

    # Initialize DDP and identify the main process for logging and checkpointing.
    local_rank = setup_ddp()
    is_main_process = local_rank == 0  # Only rank 0 logs and saves checkpoints.

    device = torch.device(f"cuda:{local_rank}")
    torch.backends.cudnn.benchmark = True

    if is_main_process:
        print(f"Training on 2 RTX 3090 GPUs via DDP.")
        os.makedirs(config["save_dir"], exist_ok=True)
        wandb.init(
            project="3D_sparse_sampling_inpainting",
            job_type="training_diffusion",
            config=config,
        )

    data_root = config["data_root"]

    # Prepare sparse training and validation data for diffusion training.
    train_loader, val_loader, _, _ = load_and_process_data(
        data_root=data_root,
        batch_size=config["batch_size"],
        mode="diffusion",
        channels=config["channels"],
    )

    # Construct the diffusion noise schedule and training objective.
    betas = get_named_beta_schedule("linear", config["diffusion_steps"])

    diffusion = GaussianDiffusion(
        betas=betas,
        model_mean_type=ModelMeanType.EPSILON,
        model_var_type=ModelVarType.LEARNED,  # or FIXED_SMALL
        loss_type=LossType.MSE,
        rescale_timesteps=False,
    )
    early_stopping = EarlyStopping(patience=10, min_delta=1e-5)

    # Initialize the 3D RePaint diffusion model.
    model = Diff(
        image_size=config["image_size"],
        channels=config["channels"],
        model_channels=config["model_channels"],
        num_res_blocks=config["num_res_blocks"],
        dropout=config["dropout"],
        channel_mult=config["channel_mult"],
        conv_resample=True,
        dims=3,
        use_checkpoint=False,
        use_fp16=False,
        use_scale_shift_norm=config["use_scale_shift_norm"],
        resblock_updown=False,
        diffusion_steps=config["diffusion_steps"],
        num_heads=config["num_heads"],
    ).to(device)

    # Wrap the model for distributed data-parallel training.
    model = DDP(model, device_ids=[local_rank], output_device=local_rank)

    # EMA smooths model parameters over recent training updates.
    ema = EMA(model.module, decay=0.999)

    optimizer = optim.AdamW(model.parameters(), lr=config["learning_rate"])
    train_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer=optimizer,
        T_max=config["max_steps"] // config["accum_steps"],
        eta_min=1e-7,
    )

    # Enable automatic mixed precision and gradient scaling.
    scaler = torch.amp.GradScaler("cuda")

    # ========================================================
    # TRAINING LOOP
    # ========================================================

    train_iter = iter(train_loader)
    global_step = 0  # Steps with optimizer updates.
    step = 0  # Microsteps used for gradient accumulation.
    last_val_step = -1  # Prevent repeated validation at the same global step.
    last_check_step = -1  # Prevent repeated checkpointing at the same global step.
    accum_steps = config["accum_steps"]
    running_loss = 0.0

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

        patch = batch.to(device)

        # Sample a diffusion timestep independently for each training sample.
        t = torch.randint(
            0,
            diffusion.num_timesteps,
            (patch.shape[0],),
            device=device,
        ).long()

        optimizer.zero_grad()

        # Compute the diffusion training objective under automatic mixed precision.
        with torch.amp.autocast("cuda"):
            loss_dict = diffusion.training_losses(model, patch, t)

        raw_loss = loss_dict["loss"].mean().float()
        loss = raw_loss.to(torch.float32) / accum_steps
        scaler.scale(loss).backward()

        # Update model parameters only after the configured accumulation steps.
        if (step + 1) % accum_steps == 0:
            scaler.unscale_(optimizer)

            # Clip gradients and skip updates containing non-finite values.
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

        # Reduce the loss across all GPUs for consistent logging.
        loss_reduced = raw_loss.detach().clone()
        dist.all_reduce(loss_reduced, op=dist.ReduceOp.SUM)
        loss_reduced = loss_reduced.item() / dist.get_world_size()

        running_loss += loss_reduced

        step += 1

        # ------------------
        # OPTIMIZER STEP + LOGGING
        # ------------------

        if step % accum_steps == 0:
            global_step += 1

            # Compute the average loss over the accumulated microsteps.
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

            # Synchronize all processes before validation.
            dist.barrier()
            model.eval()

            if is_main_process:
                raw_model_state = {
                    k: v.cpu().clone() for k, v in model.module.state_dict().items()
                }

            # Apply EMA weights on all GPUs for consistent evaluation.
            ema.apply_shadow(model.module)

            val_losses = []

            val_iter = iter(val_loader)
            val_range = range(config["num_val_batches"])

            # Create a progress bar for validation on the main process.
            if is_main_process:
                val_range = tqdm(
                    val_range,
                    desc="Validation",
                    leave=False,  # Remove the bar after validation.
                )

            with torch.no_grad():

                for i in val_range:

                    try:
                        val_batch = next(val_iter)

                    except StopIteration:
                        val_iter = iter(val_loader)
                        val_batch = next(val_iter)

                    # Split validation batches across GPUs.
                    if i % dist.get_world_size() != dist.get_rank():
                        continue

                    val_patch = val_batch.to(device)

                    # Sample diffusion timesteps for the validation batch.
                    val_t = torch.randint(
                        0,
                        diffusion.num_timesteps,
                        (val_patch.shape[0],),
                        device=device,
                    ).long()

                    with torch.amp.autocast("cuda"):

                        val_loss_dict = diffusion.training_losses(
                            model, val_patch, val_t
                        )

                        val_loss = val_loss_dict["loss"].mean()

                    val_losses.append(val_loss.item())

            # Compute the local mean validation loss.
            local_val = torch.tensor(
                np.mean(val_losses) if len(val_losses) > 0 else 0.0, device=device
            )

            # Reduce validation loss across all GPUs.
            dist.all_reduce(local_val, op=dist.ReduceOp.SUM)

            avg_val = local_val.item() / dist.get_world_size()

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

            # Restore the original model weights on all GPUs.
            ema.restore(model.module)

            model.train()

            stop_training = early_stopping.stop if is_main_process else False

            stop_flag = torch.tensor(int(stop_training), device=device)

            # Broadcast the early-stopping decision to all processes.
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
        ):  # Is true with global_step = 0.
            last_check_step = global_step

            # Keep a CPU copy of the current non-EMA model state.
            checkpoint_model_state = {
                k: v.cpu().clone() for k, v in model.module.state_dict().items()
            }

            # Temporarily apply EMA weights for checkpointing.
            ema.apply_shadow(model.module)
            save_path = f"{config['save_dir']}/model_step{step}.pth"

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

            # Restore the non-EMA model weights after saving.
            ema.restore(model.module)

    # ========================================================
    # FINAL CHECKPOINT
    # ========================================================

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


# Run with tmux:
# tmux
# torchrun --nproc_per_node=2 train_repaint.py

# At the end, run pkill -f wandb if W&B is used in tmux.
