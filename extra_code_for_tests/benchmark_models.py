"""
Single-GPU Benchmark: DenseNet vs DenseNet+Global
Calculates Params, Peak VRAM, and Inference Time (s/volume) for 10 random volumes.
Outputs live metrics after each volume and a summary at the end.
"""

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from tqdm import tqdm

sys.path.append(os.path.abspath(".."))
from src.model_densenet import DenseNet, DenseNet_with_global

# =========================================================
# CONFIGURATION
# =========================================================

model_config = {
    "num_dense_blocks": 5,
    "num_layers_per_block": 5,
    "number_of_channels": 10,
    "channels": "HE",  # Supports H, E, or HE channels.
    "n_heads": 4,
}

# =========================================================
# GAUSSIAN WEIGHTS (Für Overlap Blending)
# =========================================================
def gaussian_1d(length, sigma=None):
    if sigma is None:
        sigma = length / 6
    x = np.arange(length)
    center = (length - 1) / 2
    g = np.exp(-0.5 * ((x - center) / sigma) ** 2)
    return g

def gaussian_3d(dz, dy, dx):
    gz = gaussian_1d(dz)
    gy = gaussian_1d(dy)
    gx = gaussian_1d(dx)
    return (gz[:, None, None] * gy[None, :, None] * gx[None, None, :]).astype(np.float32)

# =========================================================
# MODEL INFERENCE
# =========================================================
def run_model(model, patch, g_vol, device):
    if g_vol is None:
        patch = torch.from_numpy(patch).unsqueeze(0).to(device)
        with torch.inference_mode():
            with torch.autocast(device_type="cuda"):
                pred = model(patch)
    else:
        patch = torch.from_numpy(patch).unsqueeze(0).to(device)
        with torch.inference_mode():
            with torch.autocast(device_type="cuda"):
                pred = model(patch, g_vol)
    return pred[0].cpu().numpy()

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# =========================================================
# BENCHMARK PIPELINE
# =========================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path_local", default="/home/rishabh/Desktop/3D_sparse_sampling_inpainting/densenet_exps_new/best_model.pth")
    parser.add_argument("--model_path_global", default="/home/rishabh/Desktop/3D_sparse_sampling_inpainting/densenet_with_global_exps_new/best_model.pth")
    parser.add_argument("--volume_dir", default="/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated")
    parser.add_argument("--coords_path", default="/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/patch_coordinates_test_128_overlap_25.json")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Verwende Device: {device}")

    # =====================================================
    # MODELLE INITIALISIEREN & PARAMETER ZÄHLEN
    # =====================================================
    print("\nInitialisiere Modelle (Ohne Koordinaten)...")
    
    model_local = DenseNet(
        num_dense_blocks=model_config["num_dense_blocks"],
        num_layers_per_block=model_config["num_layers_per_block"],
        channels=model_config["channels"],
        number_of_channels=model_config["number_of_channels"],
        n_heads=model_config["n_heads"],
    ).to(device)

    model_global = DenseNet_with_global(
        num_dense_blocks=model_config["num_dense_blocks"],
        num_layers_per_block=model_config["num_layers_per_block"],
        channels=model_config["channels"],
        number_of_channels=model_config["number_of_channels"],
        n_heads=model_config["n_heads"],
    ).to(device)

    # Gewichte laden
    if os.path.exists(args.model_path_local):
        model_local.load_state_dict(torch.load(args.model_path_local, map_location=device)["ema_model"])
    if os.path.exists(args.model_path_global):
        model_global.load_state_dict(torch.load(args.model_path_global, map_location=device)["ema_model"])
    
    model_local.eval()
    model_global.eval()

    params_local = count_parameters(model_local)
    params_global = count_parameters(model_global)

    print(f"\n{'='*55}")
    print(f"Modell-Parameter:")
    print(f"  Local Model:  {params_local:,}")
    print(f"  Global Model: {params_global:,}")
    print(f"{'='*55}\n")

    # =====================================================
    # VOLUMEN & METADATEN LADEN
    # =====================================================
    all_volume_paths = sorted(Path(args.volume_dir).glob("*.h5"))
    if len(all_volume_paths) == 0:
        raise ValueError("Keine H5-Dateien gefunden!")
    
    sample_size = min(10, len(all_volume_paths))
    selected_volumes = random.sample(all_volume_paths, sample_size)
    print(f"{sample_size} zufällige Volumen ausgewählt. Starte Benchmarking...\n")

    with open(args.coords_path, "r") as f:
        meta = json.load(f)

    benchmarks_local = {"times": [], "vram": []}
    benchmarks_global = {"times": [], "vram": []}

    out_ch = 2 if model_config["channels"] == "HE" else 1

    # Header für die Live-Ausgabe drucken
    print(f"{'Volumen ID':<25} | {'Model':<12} | {'Zeit (s)':<10} | {'Peak VRAM (MB)':<15}")
    print("-" * 70)

    # =====================================================
    # BENCHMARK SCHLEIFE
    # =====================================================
    for idx, volume_path in enumerate(selected_volumes, 1):
        volume_id = volume_path.stem
        volume_id = re.sub(r"_sparse\d+", "", volume_id)
        volume_id = volume_id.replace("_interpolated", "").replace("_full", "")

        base_dir = volume_path.parent.parent
        global_path = base_dir / "downsampled_256" / f"{volume_id}_sparse5_downsampled.h5"

        volume_meta = [m for m in meta if m["volume_id"] == volume_id]
        if len(volume_meta) == 0:
            continue

        # 1. Daten laden (Interpolation)
        with h5py.File(volume_path, "r") as f_interp:
            if model_config["channels"] == "HE":
                interp = np.stack([f_interp["H"][:], f_interp["E"][:]], axis=0).astype(np.float32)
            else:
                interp = f_interp[model_config["channels"]][:].astype(np.float32)

        # 2. Daten laden (Downsampled Global Context)
        with h5py.File(global_path, "r", swmr=True, libver="latest") as f:
            if model_config["channels"] == "HE":
                g_vol = np.stack([f["H"][:], f["E"][:], f["confidence"][:]], axis=0)
            else:
                g_vol = np.stack([f[model_config["channels"]][:], f["confidence"][:]], axis=0)
            g_vol = torch.from_numpy(g_vol.astype(np.float32)).unsqueeze(0).to(device)

        max_x = max(m["start_coord"][2] + m["patch_size"][2] for m in volume_meta)
        max_y = max(m["start_coord"][1] + m["patch_size"][1] for m in volume_meta)
        max_z = max(m["start_coord"][0] + m["patch_size"][0] for m in volume_meta)

        dz, dy, dx = volume_meta[0]["patch_size"]
        w = gaussian_3d(dz, dy, dx)
        w_exp = np.repeat(w[None, ...], out_ch, axis=0) if out_ch > 1 else w[None, ...]

        # -------------------------------------------------
        # BENCHMARK: LOCAL MODEL
        # -------------------------------------------------
        recon_local = np.zeros((out_ch, max_z, max_y, max_x), dtype=np.float32)
        weight_local = np.zeros((1, max_z, max_y, max_x), dtype=np.float32)
        
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        start_time = time.time()
        
        for item in volume_meta:
            z, y, x = item["start_coord"]
            dz, dy, dx = item["patch_size"]
            patch = interp[:, z : z + dz, y : y + dy, x : x + dx]
            
            pred = run_model(model_local, patch, None, device)
            
            recon_local[:, z : z + dz, y : y + dy, x : x + dx] += pred * w_exp
            weight_local[:, z : z + dz, y : y + dy, x : x + dx] += w
            
        time_local = time.time() - start_time
        vram_local = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        
        benchmarks_local["times"].append(time_local)
        benchmarks_local["vram"].append(vram_local)

        # -------------------------------------------------
        # BENCHMARK: GLOBAL MODEL
        # -------------------------------------------------
        recon_global = np.zeros((out_ch, max_z, max_y, max_x), dtype=np.float32)
        weight_global = np.zeros((1, max_z, max_y, max_x), dtype=np.float32)
        
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        start_time = time.time()

        for item in volume_meta:
            z, y, x = item["start_coord"]
            dz, dy, dx = item["patch_size"]
            patch = interp[:, z : z + dz, y : y + dy, x : x + dx]
            
            pred = run_model(model_global, patch, g_vol, device)
            
            recon_global[:, z : z + dz, y : y + dy, x : x + dx] += pred * w_exp
            weight_global[:, z : z + dz, y : y + dy, x : x + dx] += w
            
        time_global = time.time() - start_time
        vram_global = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        
        benchmarks_global["times"].append(time_global)
        benchmarks_global["vram"].append(vram_global)

        # -------------------------------------------------
        # LIVE AUSGABE FÜR DIESES VOLUMEN
        # -------------------------------------------------
        disp_id = (volume_id[:22] + "..") if len(volume_id) > 24 else volume_id
        print(f"[{idx:02d}/10] {disp_id:<20} | Local        | {time_local:<10.2f} | {vram_local:<15.0f}")
        print(f"{'':<27} | Global       | {time_global:<10.2f} | {vram_global:<15.0f}")
        print("-" * 70)

    # =====================================================
    # ERGEBNISSE AUSGEBEN (SUMMARY)
    # =====================================================
    print("\n" + "="*55)
    print(" BENCHMARK ERGEBNISSE (Durchschnitt über verarbeitete Volumen)")
    print("="*55)
    
    avg_time_local = np.mean(benchmarks_local['times'])
    avg_vram_local = np.mean(benchmarks_local['vram'])
    
    avg_time_global = np.mean(benchmarks_global['times'])
    avg_vram_global = np.mean(benchmarks_global['vram'])

    print(f"[DenseNet Local]")
    print(f"  Parameter:          {params_local:,}")
    print(f"  Durchschnittszeit:  {avg_time_local:.2f} s/volume")
    print(f"  Peak VRAM:          {avg_vram_local:.0f} MB")
    print("-" * 55)
    
    print(f"[DenseNet + Global]")
    print(f"  Parameter:          {params_global:,}")
    print(f"  Durchschnittszeit:  {avg_time_global:.2f} s/volume")
    print(f"  Peak VRAM:          {avg_vram_global:.0f} MB")
    print("="*55)

if __name__ == "__main__":
    main()