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
from src.model_densenet import DenseNet_with_global_cord

# Enable CuDNN benchmark for speed boost on fixed input sizes
torch.backends.cudnn.benchmark = True
# Fix for OpenMP error on some systems
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


# ---- CONFIGURATION ----
config = {
    "data_root": "/media/rishabh/SSD_1/XU2024",
    "batch_size": 1,
    "num_dense_blocks": 5,
    "num_layers_per_block": 5,
    "number_of_channels": 10,  # number of channels in DenseNet
    "save_dir": "./densenet_with_global_mousebrain_cord_exps_new",
    "learning_rate": 2e-4,
    "accum_steps": 2,
    "channels": "image",
    "n_heads": 4,
    "max_steps": 300000,  # max micro steps, loss update only every accum steps
    "val_interval": 500,  # countet in global steps
    "save_interval": 1000,  # countet in global steps
    "num_val_batches": 1000,
    "alpha": 0.95,  # balance between losses
    "early_stopping_start": 50000,
}


# ---- DDP setup ----
def setup_ddp():
    """Initialized Distributed Data Parallel Environment"""
    dist.init_process_group(
        backend="nccl",
        timeout=timedelta(hours=2),
    )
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
    def __init__(self, patience=15, min_delta=0.0, start_step=0):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0
        self.stop = False
        self.start_step = start_step

    def step(self, val_loss, global_step):
        if global_step < self.start_step:
            return False
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return True  # improvement
        else:
            self.counter += 1

        if self.counter >= self.patience:
            self.stop = True

        return False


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
            job_type="training_densenet_mousebrain",
            config=config,
        )

    data_root = config["data_root"]

    # Prepare Data
    train_loader, val_loader, _, _ = load_and_process_data(
        data_root=data_root,
        batch_size=config["batch_size"],
        mode="dense_global_cord",
        total_training_steps=config["max_steps"],
    )

    early_stopping = EarlyStopping(
        patience=10, min_delta=1e-5, start_step=config["early_stopping_start"]
    )

    model = DenseNet_with_global_cord(
        num_dense_blocks=config["num_dense_blocks"],
        num_layers_per_block=config["num_layers_per_block"],
        channels=config["channels"],
        number_of_channels=config["number_of_channels"],
        n_heads=config["n_heads"],
    ).to(device)
    # load existing weights
    ckpt = torch.load(
        "/home/rishabh/Desktop/3D_sparse_sampling_inpainting/densenet_with_global_cord_exps_new/best_model.pth",
        map_location="cpu",
    )
    old = ckpt["model"]

    model_dict = model.state_dict()
    new_state = {}

    for k, v in old.items():

        if k not in model_dict:
            continue

        # ===== INPUT LAYER FIX =====
        if k == "init_conv.weight":
            image_weight = v[:, :2].mean(dim=1, keepdim=True)
            coord_weight = v[:, 2:]
            new_state[k] = torch.cat([image_weight, coord_weight], dim=1)
            continue

        if k == "init_conv.bias":
            new_state[k] = v
            continue

        # ===== FINAL LAYER =====
        if k == "final_conv.weight" or k == "final_conv.bias":
            continue  # dont load final layer

        # ===== NORMAL CASE =====
        if model_dict[k].shape == v.shape:
            new_state[k] = v

    model.load_state_dict(new_state, strict=False)
    model = DDP(model, device_ids=[local_rank], output_device=local_rank)
    # decay=0.999 means we average over roughly the last 1000 steps
    ema = EMA(model.module, decay=0.999)

    optimizer = optim.AdamW(model.parameters(), lr=config["learning_rate"])
    old_max_steps = 150000
    train_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer=optimizer, T_max=old_max_steps // config["accum_steps"], eta_min=1e-7
    )

    l1_loss = nn.L1Loss()
    ssim_loss = SSIMLoss(spatial_dims=3, data_range=1.0)
    alpha = config["alpha"]

    scaler = torch.amp.GradScaler("cuda")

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

        with torch.amp.autocast("cuda"):
            pred = model(patch, gVol)
            l1 = l1_loss(pred, gt)
        ssim = ssim_loss(pred.float(), gt.float())  # outside AMP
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
                if global_step < old_max_steps // config["accum_steps"]:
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
                    if i % dist.get_world_size() != dist.get_rank():
                        continue

                    val_patch = val_batch[0].to(device)
                    val_gt = val_batch[1].to(device)
                    val_gVol = val_batch[2].to(device)

                    with torch.amp.autocast("cuda"):
                        val_pred = model(val_patch, val_gVol)
                        val_l1 = l1_loss(val_pred, val_gt)

                    val_ssim = ssim_loss(val_pred.float(), val_gt.float())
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

                is_best = early_stopping.step(avg_val, global_step)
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
# torchrun --nproc_per_node=2 train_densenet_with_global_mousebrain_cord.py

# add the end pkill -f wandb if used tmux
