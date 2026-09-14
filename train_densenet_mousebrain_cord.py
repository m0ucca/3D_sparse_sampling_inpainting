"""
Distributed training script for the coordinate-conditioned 3D DenseNet on mousebrain data.

Main stages:
1. Initialize distributed training and rank-specific random seeds.
2. Load mousebrain training and validation patches.
3. Initialize the coordinate-conditioned DenseNet and adapt pretrained weights.
4. Train with gradient accumulation and mixed-precision execution.
5. Validate using EMA weights and perform early stopping.
6. Save best, periodic, and final model checkpoints.

Input:
    Mousebrain 3D image data loaded through `load_and_process_data`.
    The model uses a single input image channel together with three
    normalized spatial coordinate channels.

Output:
    Trained model checkpoints containing model, EMA, optimizer, and
    scheduler states.

Usage:
    torchrun --nproc_per_node=2 train_densenet_mousebrain_cord.py

    The script is intended for distributed training on two GPUs.
"""

import os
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
from src.dataloader_mousebrain import load_and_process_data
from src.ema import EMA
from src.model_densenet import DenseNet_Cord

# Enable CuDNN benchmark for speed boost on fixed input sizes
torch.backends.cudnn.benchmark = True
# Fix for OpenMP error on some systems
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


# ============================================================
# CONFIGURATION
# ============================================================
config = {
    "data_root": "/media/rishabh/SSD_1/XU2024",
    "batch_size": 1,
    "num_dense_blocks": 5,
    "num_layers_per_block": 5,
    "number_of_channels": 10,  # Number of channels in DenseNet
    "save_dir": "./densenet_mousebrain_cord_exps_new",
    "learning_rate": 2e-4,
    "accum_steps": 2,
    "channels": "image",
    "n_heads": 4,
    "max_steps": 300000,  # Maximum microsteps; loss update occurs every accum_steps
    "val_interval": 500,  # Validation interval in global steps
    "save_interval": 1000,  # Checkpoint interval in global steps
    "num_val_batches": 1000,
    "alpha": 0.95,  # Balance between L1 and SSIM losses
}


# ============================================================
# DDP SETUP
# ============================================================
def setup_ddp():
    """Initialize the distributed training environment and rank-specific seeds."""
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)

    # Use different seeds per GPU so distributed workers sample different patches.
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
# EARLY STOPPING
# ============================================================
class EarlyStopping:
    """Track validation loss and stop training after repeated non-improvement."""

    def __init__(self, patience=15, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0
        self.stop = False

    def step(self, val_loss):
        """
        Update the early-stopping state using the current validation loss.

        Args:
            val_loss: Current validation loss.

        Returns:
            True if the validation loss improved enough to become the new best.
        """
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return True  # Improvement
        else:
            self.counter += 1

        if self.counter >= self.patience:
            self.stop = True

        return False


# ============================================================
# TRAINING
# ============================================================
def train():
    """Run distributed mousebrain DenseNet training and checkpointing."""

    # Initialize DDP and select the GPU assigned to this process.
    local_rank = setup_ddp()
    is_main_process = local_rank == 0  # Only rank 0 logs and saves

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

    # Prepare mousebrain training and validation data.
    train_loader, val_loader, _, _ = load_and_process_data(
        data_root=data_root,
        batch_size=config["batch_size"],
        mode="dense_cord",
        total_training_steps=config["max_steps"],
    )

    early_stopping = EarlyStopping(patience=10, min_delta=1e-5)

    # Initialize the coordinate-conditioned DenseNet.
    model = DenseNet_Cord(
        num_dense_blocks=config["num_dense_blocks"],
        num_layers_per_block=config["num_layers_per_block"],
        channels=config["channels"],
        number_of_channels=config["number_of_channels"],
        n_heads=config["n_heads"],
    ).to(device)

    # Load pretrained weights and adapt the input layer from the previous
    # H/E configuration to the single-channel mousebrain input.
    ckpt = torch.load(
        "/home/rishabh/Desktop/3D_sparse_sampling_inpainting/densenet_cord_exps_new/best_model.pth",
        map_location="cpu",
    )
    old = ckpt["model"]

    model_dict = model.state_dict()
    new_state = {}

    for k, v in old.items():

        if k not in model_dict:
            continue

        # Convert the pretrained image channels to a single image channel
        # while preserving the coordinate-channel weights.
        if k == "init_conv.weight":
            image_weight = v[:, :2].mean(dim=1, keepdim=True)
            coord_weight = v[:, 2:]
            new_state[k] = torch.cat([image_weight, coord_weight], dim=1)
            continue

        if k == "init_conv.bias":
            new_state[k] = v
            continue

        # Do not reuse the previous output layer because the target
        # reconstruction configuration differs.
        if k == "final_conv.weight" or k == "final_conv.bias":
            continue  # Intentionally not loaded

        # Load all remaining parameters whose shapes are compatible.
        if model_dict[k].shape == v.shape:
            new_state[k] = v

    model.load_state_dict(new_state, strict=False)
    model = DDP(model, device_ids=[local_rank], output_device=local_rank)

    # EMA smooths model weights over training updates.
    # A decay of 0.999 averages approximately the most recent 1000 updates.
    ema = EMA(model.module, decay=0.999)

    optimizer = optim.AdamW(model.parameters(), lr=config["learning_rate"])

    # Keep the scheduler horizon aligned with the original training configuration.
    old_max_steps = 150000
    train_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer=optimizer, T_max=old_max_steps // config["accum_steps"], eta_min=1e-7
    )

    # Combine voxel-wise L1 reconstruction with structural similarity loss.
    l1_loss = nn.L1Loss()
    ssim_loss = SSIMLoss(spatial_dims=3, data_range=1.0)
    alpha = config["alpha"]

    # Enable automatic mixed-precision gradient scaling.
    scaler = torch.amp.GradScaler("cuda")

    # ============================================================
    # TRAINING LOOP
    # ============================================================
    train_iter = iter(train_loader)
    global_step = 0  # Steps with optimizer updates
    step = 0  # Microsteps used for gradient accumulation
    last_val_step = -1  # Prevent repeated validation at the same global step
    last_check_step = -1  # Prevent repeated checkpointing at the same global step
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

        # Run the model and compute the L1 component under automatic mixed precision.
        with torch.amp.autocast("cuda"):
            pred = model(patch)
            l1 = l1_loss(pred, gt)

        # Compute SSIM outside AMP for numerical stability.
        ssim = ssim_loss(pred.float(), gt.float())
        raw_loss = alpha * l1 + (1 - alpha) * ssim
        loss = raw_loss / accum_steps
        scaler.scale(loss).backward()

        # Perform an optimizer update only after the configured number
        # of microsteps has been accumulated.
        if (step + 1) % accum_steps == 0:
            scaler.unscale_(optimizer)

            # Clip gradients and skip the update if gradients are invalid.
            total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if torch.isfinite(total_norm):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                ema.update(model.module)
                if global_step < old_max_steps // config["accum_steps"]:
                    train_scheduler.step()
            else:
                print("Skipped optimizer step due to NaN/Inf grads")
                optimizer.zero_grad()
                scaler.update()

        # Reduce loss across all GPUs for consistent logging.
        loss_reduced = raw_loss.detach().clone()
        dist.all_reduce(loss_reduced, op=dist.ReduceOp.SUM)
        loss_reduced = loss_reduced.item() / dist.get_world_size()

        running_loss += loss_reduced

        step += 1

        # ============================================================
        # OPTIMIZER STEP + LOGGING
        # ============================================================
        if step % accum_steps == 0:
            global_step += 1

            # Compute the mean loss over the accumulated microsteps.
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

        # ============================================================
        # VALIDATION
        # ============================================================
        if (
            global_step > 0
            and global_step % config["val_interval"] == 0
            and global_step != last_val_step
        ):

            last_val_step = global_step

            # Synchronize all workers before validation.
            dist.barrier()

            model.eval()

            # Preserve the current non-EMA weights before applying EMA weights.
            if is_main_process:
                raw_model_state = {
                    k: v.cpu().clone() for k, v in model.module.state_dict().items()
                }

            # Apply EMA weights on every GPU for consistent evaluation.
            ema.apply_shadow(model.module)

            val_losses = []
            val_iter = iter(val_loader)

            val_range = range(config["num_val_batches"])

            # Create a validation progress bar only on the main process.
            if is_main_process:
                val_range = tqdm(
                    val_range,
                    desc="Validation",
                    leave=False,  # Remove the bar after validation
                )

            with torch.no_grad():

                for i in val_range:

                    # Distribute validation batches across GPUs.
                    try:
                        val_batch = next(val_iter)
                    except StopIteration:
                        val_iter = iter(val_loader)
                        val_batch = next(val_iter)
                    if i % dist.get_world_size() != dist.get_rank():
                        continue

                    val_patch = val_batch[0].to(device)
                    val_gt = val_batch[1].to(device)

                    with torch.amp.autocast("cuda"):
                        val_pred = model(val_patch)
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

            # ============================================================
            # VALIDATION LOGGING + EARLY STOPPING
            # ============================================================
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

            # Restore original model weights on all GPUs.
            ema.restore(model.module)

            model.train()

            # Broadcast the early-stopping decision from rank 0.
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

        # ============================================================
        # PERIODIC CHECKPOINT
        # ============================================================
        if (
            global_step > 0
            and global_step % config["save_interval"] == 0
            and is_main_process
            and global_step != last_check_step
        ):  # Prevent repeated checkpointing at the same global step
            last_check_step = global_step

            # Preserve the current non-EMA model weights before applying EMA.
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

    # ============================================================
    # FINAL CHECKPOINT
    # ============================================================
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
# torchrun --nproc_per_node=2 train_densenet_mousebrain_cord.py

# At the end, run `pkill -f wandb` if W&B processes remain active in tmux.
