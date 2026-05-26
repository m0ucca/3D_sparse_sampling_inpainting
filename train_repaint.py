import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from pathlib import Path
from src.model_repaint import Diff
from src.dataloader import load_and_process_data
from src.ema import EMA
import wandb
# Enable CuDNN benchmark for speed boost on fixed input sizes
torch.backends.cudnn.benchmark = True
# Fix for OpenMP error on some systems
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# ---- CONFIGURATION ----
config = {
    "data_root" : "/media/rishabh/8750e5f0-bb20-4166-a89f-b35438027078/Data_Pathology_3D/subvolumes",
    "batch_size": 2,
    "save_dir": "./diff_exps_new",
    "learning_rate": 1e-4,
    "channels": "E", #or "H" or "HE"
    "max_steps": 1000000,
    "val_interval": 10000,
    "save_interval": 20000,
    "num_val_batches": 100,
    "image_size":64,
    "model_channels":128,
    "num_res_blocks":2,
    "dropout":0,
    "channel_mult":(1, 2, 3, 4),
    "use_scale_shift_norm": True,
    "diffusion_steps":1000,
}
# ---- EARLY STOPPING CLASS ----
class EarlyStopping:
    def __init__(self, patience=15, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float('inf')
        self.counter = 0
        self.stop = False
        self.best_state_dict = None  # safes the current model 

    def step(self, val_loss, model):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            # safe only intern 
            self.best_state_dict = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            self.counter += 1

        if self.counter >= self.patience:
            self.stop = True

def train():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    os.makedirs(config["save_dir"], exist_ok=True)
    print(f"Training on {device}...")

    data_root = config["data_root"]
    
    # 2. Prepare Data
    train_loader, val_loader, _, _ = load_and_process_data(
        data_root=data_root,
        batch_size=config["batch_size"],
        mode="diffusion",
        channels=config["channels"],
    )
   
    early_stopping = EarlyStopping(patience=20, min_delta=1e-5)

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
    )
    model.to(device)
    # decay=0.999 means we average over roughly the last 1000 steps
    ema = EMA(model, decay=0.999)

    
    optimizer = optim.AdamW(model.parameters(), lr=config["learning_rate"])
    train_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer=optimizer,
        T_max=config["max_steps"],
        eta_min=1e-7
    )
    mse_loss = nn.MSELoss()

    scaler = torch.amp.GradScaler('cuda')

    # ---- THE TRAINING LOOP ----
    train_iter = iter(train_loader)

    step = 0
    running_loss = 0.0

    model.train()

    pbar = tqdm(
    total=config["max_steps"],
    desc="Training"
    )   

    while step < config["max_steps"]:

        try:
            batch = next(train_iter)

        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        patch = batch[0].to(device)
        gt = batch[1].to(device)

        optimizer.zero_grad()

        with torch.amp.autocast("cuda"):
            pred = model(patch)
            loss = mse_loss(pred, gt)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        ema.update(model)

        train_scheduler.step()

        running_loss += loss.item()
        pbar.set_postfix(loss=loss.item())

        step += 1
        pbar.update(1)

        # ------------------
        # LOGGING
        # ------------------
        if step % 50 == 0:
            avg_loss = running_loss / 50

            wandb.log({
                "train/loss": avg_loss,
                "lr": train_scheduler.get_last_lr()[0],
                "step": step
            })

            running_loss = 0.0

        # ------------------
        # VALIDATION
        # ------------------
        if step % config["val_interval"] == 0:
            ema.apply_shadow(model)

            model.eval()

            val_losses = []

            val_iter = iter(val_loader)

            with torch.no_grad():

                for _ in range(config["num_val_batches"]):

                    try:
                        val_batch = next(val_iter)

                    except StopIteration:
                        val_iter = iter(val_loader)
                        val_batch = next(val_iter)

                    val_patch = val_batch[0].to(device)
                    val_gt = val_batch[1].to(device)

                    with torch.amp.autocast("cuda"):

                        val_pred = model(val_patch)

                        val_loss = mse_loss(val_pred, val_gt)

                    val_losses.append(val_loss.item())

            avg_val = np.mean(val_losses)

            wandb.log({
                "val/loss": avg_val,
                "step": step
            })

            print(f"Step {step} | Val Loss: {avg_val:.6f}")
            early_stopping.step(avg_val, model)
            if early_stopping.stop:
                ema.restore(model)

                print(f"Early stopping triggered at step {step}")

                model.load_state_dict(
                    early_stopping.best_state_dict
                )

                save_path = f"{config['save_dir']}/model_final.pth"

                torch.save(model.state_dict(), save_path)

                print(f"Saved best model to {save_path}")
                pbar.close()
                wandb.finish()

                return
            ema.restore(model)
            model.train()

        # ------------------
        # CHECKPOINT
        # ------------------
        if step % config["save_interval"] == 0:

            ema.apply_shadow(model)

            save_path = f"{config['save_dir']}/model_step{step}.pth"

            torch.save({
                "step": step,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": train_scheduler.state_dict(),
            }, save_path)

            ema.restore(model)
    pbar.close()
    if not early_stopping.stop:
        save_path = f"{config['save_dir']}/model_final.pth"
        torch.save({
            "step": step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": train_scheduler.state_dict(),
        }, save_path)
        print(f"Saved final model. Training is done")
    wandb.finish()

if __name__ == "__main__":
    wandb.init(
    project="3D_sparse_sampling_inpainting",
    job_type="training_densenet",
    config=config 
)
    train()