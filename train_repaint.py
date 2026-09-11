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
from src.gaussian_diffusion import (GaussianDiffusion, LossType, ModelMeanType,
                                    ModelVarType, get_named_beta_schedule)
from src.model_repaint import Diff

# Enable CuDNN benchmark for speed boost on fixed input sizes
torch.backends.cudnn.benchmark = True
# Fix for OpenMP error on some systems
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
# DDP Imports
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


def setup_ddp():
    """Initialized Distributed Data Parallel Environment"""
    dist.init_process_group(backend="nccl")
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


# ---- CONFIGURATION ----
config = {
    "data_root": "/media/rishabh/8750e5f0-bb20-4166-a89f-b35438027078/Data_Pathology_3D/subvolumes",
    "batch_size": 1,
    "save_dir": "./diff_exps_new",
    "learning_rate": 1e-4,
    "accum_steps": 8,
    "channels": "HE",  # or "H" or "HE"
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


def train():
    # 1. DDP Setup
    local_rank = setup_ddp()
    is_main_process = local_rank == 0  # only rank 0 loggt/saves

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

    # 2. Prepare Data
    train_loader, val_loader, _, _ = load_and_process_data(
        data_root=data_root,
        batch_size=config["batch_size"],
        mode="diffusion",
        channels=config["channels"],
    )
    betas = get_named_beta_schedule("linear", config["diffusion_steps"])

    diffusion = GaussianDiffusion(
        betas=betas,
        model_mean_type=ModelMeanType.EPSILON,
        model_var_type=ModelVarType.LEARNED,  # or FIXED_SMALL
        loss_type=LossType.MSE,
        rescale_timesteps=False,
    )
    early_stopping = EarlyStopping(patience=10, min_delta=1e-5)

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
    model = DDP(model, device_ids=[local_rank], output_device=local_rank)
    # decay=0.999 means we average over roughly the last 1000 steps
    ema = EMA(model.module, decay=0.999)

    optimizer = optim.AdamW(model.parameters(), lr=config["learning_rate"])
    train_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer=optimizer,
        T_max=config["max_steps"] // config["accum_steps"],
        eta_min=1e-7,
    )
    scaler = torch.amp.GradScaler("cuda")

    # ---- THE TRAINING LOOP ----
    train_iter = iter(train_loader)
    global_step = 0  # steps with loss updates
    step = 0  # microsteps that uses accumulisation
    last_val_step = -1  # needed to make sure that validatio isnt calced mutliple times
    last_check_step = (
        -1
    )  # needed to make sure that checking point isnt calced mutliple times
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
        t = torch.randint(
            0,
            diffusion.num_timesteps,
            (patch.shape[0],),
            device=device,
        ).long()

        optimizer.zero_grad()

        with torch.amp.autocast("cuda"):
            loss_dict = diffusion.training_losses(model, patch, t)
        raw_loss = loss_dict["loss"].mean().float()
        loss = raw_loss.to(torch.float32) / accum_steps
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
            dist.barrier()
            model.eval()
            if is_main_process:
                raw_model_state = {
                    k: v.cpu().clone() for k, v in model.module.state_dict().items()
                }
            # EMA ON ALL GPUS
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

                    try:
                        val_batch = next(val_iter)

                    except StopIteration:
                        val_iter = iter(val_loader)
                        val_batch = next(val_iter)
                    # SPLIT VALIDATION ACROSS GPUS
                    if i % dist.get_world_size() != dist.get_rank():
                        continue

                    val_patch = val_batch.to(device)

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

            # LOCAL MEAN
            local_val = torch.tensor(
                np.mean(val_losses) if len(val_losses) > 0 else 0.0, device=device
            )

            # GLOBAL MEAN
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

            # EMA RESTORE ON ALL GPUS
            ema.restore(model.module)

            model.train()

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

            ema.restore(model.module)
    # Final safe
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
# torchrun --nproc_per_node=2 train_repaint.py

# add the end pkill -f wandb if used tmux
