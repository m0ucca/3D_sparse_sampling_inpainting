"""
Train mousebrain 3D sparse-slice inpainting with a global-volume-conditioned DenseNet.

Main stages:
    - Initialize distributed training across multiple GPUs.
    - Load sparse training and validation patches with global-volume context.
    - Initialize a global-volume-conditioned DenseNet from a pretrained checkpoint.
    - Train with L1 and 3D SSIM reconstruction losses.
    - Apply EMA, gradient accumulation, mixed precision, and cosine scheduling.
    - Validate periodically and save the best and periodic checkpoints.

Input:
    - Mousebrain HDF5 data configured through `data_root`.
    - A pretrained global DenseNet checkpoint.

Output:
    - Best, periodic, and final model checkpoints in `save_dir`.
    - Training and validation metrics logged to Weights & Biases.

Usage:
    torchrun --nproc_per_node=2 train_densenet_with_global_mousebrain.py
"""

import os
import random
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim
from monai.losses import SSIMLoss
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from tqdm import tqdm

import wandb
from src.dataloader_mousebrain import load_and_process_data
from src.ema import EMA
from src.model_densenet import DenseNet_with_global

# Enable CuDNN benchmark for fixed input sizes.
torch.backends.cudnn.benchmark = True
# Allow execution on systems with conflicting OpenMP libraries.
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


# ============================================================
# CONFIGURATION
# ============================================================

config = {
    "data_root": "/media/rishabh/SSD_1/XU2024",
    "batch_size": 1,
    "num_dense_blocks": 5,
    "num_layers_per_block": 5,
    "number_of_channels": 10,  # Number of channels in DenseNet.
    "save_dir": "./densenet_with_global_mousebrain_exps_new",
    "learning_rate": 2e-4,
    "accum_steps": 2,
    "channels": "image",
    "n_heads": 4,
    "max_steps": 150000,  # Maximum micro steps; optimizer updates occur every accum_steps.
    "val_interval": 500,  # Validation frequency in global steps.
    "save_interval": 1000,  # Checkpoint frequency in global steps.
    "num_val_batches": 1000,
    "alpha": 0.95,  # balance between losses
}


# ============================================================
# DDP SETUP
# ============================================================


def setup_ddp():
    """Initialize the distributed training environment."""
    dist.init_process_group(
        backend="nccl",
        timeout=timedelta(hours=2),
    )
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)

    # Use different seeds per GPU so data sampling is not identical across ranks.
    seed = 42 + local_rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    return local_rank


def cleanup_ddp():
    dist.destroy_process_group()


# ============================================================
# EARLY STOPPING
# ============================================================


class EarlyStopping:
    """Track validation loss and signal termination after stagnation."""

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
            return True  # Improvement detected.
        else:
            self.counter += 1

        if self.counter >= self.patience:
            self.stop = True

        return False


# ============================================================
# TRAINING
# ============================================================


def train():

    # Initialize DDP and identify the main process for logging and checkpointing.
    local_rank = setup_ddp()
    is_main_process = local_rank == 0

    device = torch.device(f"cuda:{local_rank}")
    torch.backends.cudnn.benchmark = True

    if is_main_process:
        print(f"Training on 2 RTX 3090 GPUs via DDP.")
        os.makedirs(config["save_dir"], exist_ok=True)
        wandb.init(
            project="3D_sparse_sampling_inpainting",
            job_type="training_densenet_mousebrain",
            config=config,
        )

    data_root = config["data_root"]

    # Prepare training and validation data with global-volume conditioning.
    train_loader, val_loader, _, _ = load_and_process_data(
        data_root=data_root,
        batch_size=config["batch_size"],
        mode="dense_global",
        total_training_steps=config["max_steps"],
    )

    early_stopping = EarlyStopping(patience=10, min_delta=1e-5)

    # Initialize the global-volume-conditioned DenseNet.
    model = DenseNet_with_global(
        num_dense_blocks=config["num_dense_blocks"],
        num_layers_per_block=config["num_layers_per_block"],
        channels=config["channels"],
        number_of_channels=config["number_of_channels"],
        n_heads=config["n_heads"],
    ).to(device)

    # Load compatible weights from an existing global DenseNet checkpoint.
    ckpt = torch.load(
        "/home/rishabh/Desktop/3D_sparse_sampling_inpainting/densenet_with_global_exps_new/best_model.pth",
        map_location="cpu",
    )
    old = ckpt["model"]

    model_dict = model.state_dict()
    new_state = {}

    for k, v in old.items():

        if k not in model_dict:
            continue

        # Adapt the pretrained input layer to the current input-channel configuration.
        if k == "init_conv.weight":
            new_state[k] = v.mean(dim=1, keepdim=True)
            continue

        if k == "init_conv.bias":
            new_state[k] = v
            continue

        # Keep the final layer randomly initialized for the current task.
        if k == "final_conv.weight" or k == "final_conv.bias":
            continue  # Do not load the final layer.

        # Load weights whose shapes are compatible with the current model.
        if model_dict[k].shape == v.shape:
            new_state[k] = v

    model.load_state_dict(new_state, strict=False)
    model = DDP(model, device_ids=[local_rank], output_device=local_rank)

    # EMA smooths model parameters over recent training updates.
    ema = EMA(model.module, decay=0.999)

    optimizer = optim.AdamW(model.parameters(), lr=config["learning_rate"])
    train_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer=optimizer,
        T_max=config["max_steps"] // config["accum_steps"],
        eta_min=1e-7,
    )

    # Combine L1 reconstruction loss with 3D SSIM loss.
    l1_loss = nn.L1Loss()
    ssim_loss = SSIMLoss(spatial_dims=3, data_range=1.0)
    alpha = config["alpha"]

    # Enable automatic mixed precision and gradient scaling.
    scaler = torch.amp.GradScaler("cuda")

    # ========================================================
    # TRAINING LOOP
    # ========================================================

    train_iter = iter(train_loader)
    global_step = 0  # Steps with optimizer/loss updates.
    step = 0  # Microsteps used for gradient accumulation.
    last_val_step = -1  # Prevent repeated validation at the same step.
    last_check_step = -1  # Prevent repeated checkpointing at the same step.
    running_loss = 0.0
    accum_steps = config["accum_steps"]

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

        patch = batch[0].to(device)
        gt = batch[1].to(device)
        gVol = batch[2].to(device)

        # Perform the main forward pass and L1 loss computation under AMP.
        with torch.amp.autocast("cuda"):
            pred = model(patch, gVol)
            l1 = l1_loss(pred, gt)

        # Compute SSIM outside AMP for numerical stability.
        ssim = ssim_loss(pred.float(), gt.float())
        raw_loss = alpha * l1 + (1 - alpha) * ssim
        loss = raw_loss / accum_steps
        scaler.scale(loss).backward()

        # Update the optimizer only after the configured accumulation interval.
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

        # ====================================================
        # OPTIMIZER STEP + LOGGING
        # ====================================================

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

        # ====================================================
        # VALIDATION
        # ====================================================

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

            # Apply EMA weights on all GPUs so validation uses the same model state.
            ema.apply_shadow(model.module)

            val_losses = []
            val_iter = iter(val_loader)

            val_range = range(config["num_val_batches"])

            # Display validation progress only on the main process.
            if is_main_process:
                val_range = tqdm(
                    val_range,
                    desc="Validation",
                    leave=False,  # Remove the bar after validation.
                )

            with torch.no_grad():

                for i in val_range:

                    # Split validation batches across GPUs.
                    try:
                        val_batch = next(val_iter)
                    except StopIteration:
                        val_iter = iter(val_loader)
                        val_batch = next(val_iter)
                    if i % dist.get_world_size() != dist.get_rank():
                        continue

                    val_patch = val_batch[0].to(device)
                    val_gt = val_batch[1].to(device)
                    val_gVol = val_batch[2].to(device)

                    # Perform global-volume-conditioned validation inference.
                    with torch.amp.autocast("cuda"):
                        val_pred = model(val_patch, val_gVol)
                        val_l1 = l1_loss(val_pred, val_gt)

                    val_ssim = ssim_loss(val_pred.float(), val_gt.float())
                    val_loss = alpha * val_l1 + (1 - alpha) * val_ssim

                    val_losses.append(val_loss.item())

            # Reduce validation loss across all GPUs.
            local_val = torch.tensor(
                np.mean(val_losses) if len(val_losses) > 0 else 0.0, device=device
            )

            dist.all_reduce(local_val, op=dist.ReduceOp.SUM)

            avg_val = local_val.item() / dist.get_world_size()

            # =================================================
            # LOGGING + EARLY STOPPING
            # =================================================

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

            # Restore the original non-EMA model weights on all GPUs.
            ema.restore(model.module)

            model.train()

            # Broadcast the early-stopping decision from rank 0 to all processes.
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

        # ====================================================
        # CHECKPOINT
        # ====================================================

        if (
            global_step > 0
            and global_step % config["save_interval"] == 0
            and is_main_process
            and global_step != last_check_step
        ):  # Prevent duplicate checkpoints at the same step.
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
# torchrun --nproc_per_node=2 train_densenet_with_global_mousebrain.py

# At the end, run pkill -f wandb if W&B is used in tmux.
