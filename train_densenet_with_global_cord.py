"""
Train a 3D DenseNet with global-volume conditioning and spatial coordinates
for sparse-slice H&E inpainting using distributed data parallel training.

Main stages:
1. Configure distributed execution, reproducibility, and experiment logging.
2. Load sparse H&E patches together with their global-volume context.
3. Initialize the DenseNet with global conditioning and coordinate encoding.
4. Optimize using mixed precision, gradient accumulation, L1, and SSIM losses.
5. Evaluate EMA weights periodically and apply early stopping.
6. Save best, periodic, and final model checkpoints.

Input:
    HDF5 subvolumes containing sparse H&E input patches, ground-truth patches,
    and corresponding global-volume context.

Output:
    DenseNet checkpoints containing model, EMA, optimizer, and scheduler states.
    Checkpoints are stored in the configured experiment directory.

Usage:
    torchrun --nproc_per_node=2 --timeout=7200 train_densenet_with_global_cord.py

    For single-GPU execution:
    CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29501 train_densenet_with_global_cord.py
"""

import os

# Configure distributed and HDF5 behavior before importing the relevant libraries.
os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "1"
os.environ["TORCH_DISTRIBUTED_DEBUG"] = "DETAIL"
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"
import datetime
import random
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
from src.dataloader import load_and_process_data
from src.ema import EMA
from src.model_densenet import DenseNet_with_global_cord

# Enable CuDNN benchmark for faster execution with fixed input sizes.
torch.backends.cudnn.benchmark = True
# Allow execution on systems with conflicting OpenMP runtime libraries.
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


# ============================================================
# CONFIGURATION
# ============================================================

config = {
    "data_root": "/media/rishabh/8750e5f0-bb20-4166-a89f-b35438027078/Data_Pathology_3D/subvolumes",
    "batch_size": 1,
    "num_dense_blocks": 5,
    "num_layers_per_block": 5,
    "number_of_channels": 10,  # Number of feature channels in DenseNet.
    "save_dir": "./densenet_with_global_cord_exps_new",
    "learning_rate": 2e-4,
    "accum_steps": 2,
    "channels": "HE",  # "H" or "HE"; specifies the LSFM image channels.
    "n_heads": 4,
    "max_steps": 300000,  # Maximum microsteps; optimizer updates occur every accum_steps.
    "val_interval": 500,  # Validation frequency in global steps.
    "save_interval": 1000,  # Checkpoint frequency in global steps.
    "num_val_batches": 1000,
    "alpha": 0.95,  # balance between losses
}


# ============================================================
# DISTRIBUTED TRAINING
# ============================================================


def setup_ddp():
    """Initialize the distributed training environment and random seeds."""
    dist.init_process_group(backend="nccl", timeout=datetime.timedelta(seconds=7200))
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
    """Destroy the distributed process group."""
    dist.destroy_process_group()


# ============================================================
# EARLY STOPPING
# ============================================================


class EarlyStopping:
    """Track validation loss and signal training termination after stagnation."""

    def __init__(self, patience=15, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0
        self.stop = False

    def step(self, val_loss):
        """Update the stopping state based on the current validation loss."""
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

    # Initialize DDP and derive the effective batch size across all GPUs.
    local_rank = setup_ddp()
    world_size = dist.get_world_size()
    effective_batch_size = config["batch_size"] * config["accum_steps"] * world_size

    config["effective_batch_size"] = effective_batch_size
    is_main_process = local_rank == 0

    device = torch.device(f"cuda:{local_rank}")
    torch.backends.cudnn.benchmark = True

    if is_main_process:
        config["world_size"] = world_size
        print(f"Training on {world_size} RTX 3090 GPUs via DDP.")
        os.makedirs(config["save_dir"], exist_ok=True)
        wandb.init(
            project="3D_sparse_sampling_inpainting",
            job_type="training_densenet",
            config=config,
        )

    data_root = config["data_root"]

    # Load training and validation patches together with global-volume context.
    train_loader, val_loader, _, _ = load_and_process_data(
        data_root=data_root,
        batch_size=config["batch_size"],
        mode="dense_global_cord",
        channels=config["channels"],
        total_training_steps=config["max_steps"],
        resume_step=0,
    )

    early_stopping = EarlyStopping(patience=10, min_delta=1e-5)

    # Initialize the DenseNet with global-volume conditioning and coordinates.
    model = DenseNet_with_global_cord(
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

    # Wrap the model for multi-GPU distributed training.
    model = DDP(model, device_ids=[local_rank], output_device=local_rank)

    # EMA with decay 0.999 averages model weights over a long training window.
    ema = EMA(model.module, decay=0.999)

    optimizer = optim.AdamW(model.parameters(), lr=config["learning_rate"])

    # Keep the original scheduler horizon when extending the training duration.
    old_max_steps = 150000
    train_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer=optimizer, T_max=old_max_steps // config["accum_steps"], eta_min=1e-7
    )

    # Combine L1 reconstruction loss with 3D SSIM loss.
    l1_loss = nn.L1Loss()
    ssim_loss = SSIMLoss(spatial_dims=3, data_range=1.0)
    alpha = config["alpha"]

    # Enable automatic mixed precision and gradient scaling.
    scaler = torch.amp.GradScaler("cuda")

    # Initialize iterators and counters for microsteps and optimizer updates.
    train_iter = iter(train_loader)
    global_step = 0  # Steps with optimizer and scheduler updates.
    step = 0  # Microsteps used for gradient accumulation.
    last_val_step = -1  # Prevent duplicate validation at the same global step.
    last_check_step = (
        -1
    )  # Prevent duplicate checkpoint creation at the same global step.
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

        # Run local-patch reconstruction conditioned on the global volume.
        with torch.amp.autocast("cuda"):
            pred = model(patch, gVol)
            l1 = l1_loss(pred, gt)

        # Compute SSIM in full precision for numerical stability.
        ssim = ssim_loss(pred.float(), gt.float())
        raw_loss = alpha * l1 + (1 - alpha) * ssim
        loss = raw_loss / accum_steps
        scaler.scale(loss).backward()

        # Update model parameters only after the configured accumulation interval.
        if (step + 1) % accum_steps == 0:
            scaler.unscale_(optimizer)

            # Clip gradients and skip the optimizer update if they are non-finite.
            total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if torch.isfinite(total_norm):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                ema.update(model.module)

                # Advance the scheduler only through its original training horizon.
                if global_step < old_max_steps // config["accum_steps"]:
                    train_scheduler.step()
            else:
                print("Skipped optimizer step due to NaN/Inf grads")
                optimizer.zero_grad()
                scaler.update()

        # Reduce the training loss across all DDP processes for consistent logging.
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
            # Average the accumulated microstep losses for logging.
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

            # Synchronize all processes before switching to evaluation.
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
                    leave=False,  # Remove the progress bar after validation.
                )

            with torch.no_grad():

                for i in val_range:

                    # Split validation batches across GPUs so each rank evaluates
                    # a different subset of the requested validation iterations.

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

                    # Run global-conditioned validation inference with mixed precision.
                    with torch.amp.autocast("cuda"):
                        val_pred = model(val_patch, val_gVol)
                        val_l1 = l1_loss(val_pred, val_gt)

                    # Compute SSIM in full precision.
                    val_ssim = ssim_loss(val_pred.float(), val_gt.float())
                    val_loss = alpha * val_l1 + (1 - alpha) * val_ssim

                    val_losses.append(val_loss.item())

            # Reduce the mean validation loss across all GPUs.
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

                    # Save the raw model state together with EMA and optimizer states.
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

        # ------------------
        # CHECKPOINT
        # ------------------
        if (
            global_step > 0
            and global_step % config["save_interval"] == 0
            and is_main_process
            and global_step != last_check_step
        ):  # True when a new checkpoint interval is reached.
            last_check_step = global_step
            checkpoint_model_state = {
                k: v.cpu().clone() for k, v in model.module.state_dict().items()
            }

            # Temporarily apply EMA weights while storing the EMA state.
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

    # Save the final training state after the main training loop completes.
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
# torchrun --nproc_per_node=2 --timeout=7200 train_densenet_with_global_cord.py
# CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=29501 train_densenet_with_global_cord.py

# At the end, run `pkill -f wandb` if W&B remains active in tmux.
