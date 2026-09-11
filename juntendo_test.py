


import microsim.schema as ms
from microsim.schema.space import ShapeScaleSpace
from scipy.signal import fftconvolve
import psfmodels as psfm
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
import numpy as np
import h5py
import xarray as xr
from microsim.schema.dimensions import Axis
import napari
import json
from microsim.schema.space import ShapeScaleSpace, DownscaledSpace
import tifffile
from scipy.ndimage import gaussian_filter
from skimage.measure import block_reduce
# ==========================================================
# LOAD NORMALIZED VOLUME
# ==========================================================

path = "/home/rishabh/Desktop/real_data/20260723072207/20250822_Lung6㎜_BA-ANP_all-mini_Pseudo_HE.tif"
img = tifffile.imread(path)

channel_1 = img[:, 0, :, :]
z_size = 64
y_size = 500
x_size = 500

gt = channel_1[
    0:0+z_size,
    700:700+y_size,
    1000:1000+x_size
]
comp=channel_1[
    185:185+z_size,
    700:700+y_size,
    1000:1000+x_size
]
combined = np.concatenate([
    gt.ravel(),
    comp.ravel()
])

p_low = np.percentile(combined, 0.5)
p_high = np.percentile(combined, 99.5)

print("Combined percentile:", p_low, p_high)

gt = np.clip(gt, p_low, p_high)
gt = (gt - p_low) / (p_high - p_low)

comp = np.clip(comp, p_low, p_high)
comp = (comp - p_low) / (p_high - p_low)

gt = gt.astype(np.float32)
comp = comp.astype(np.float32)
print("Percentile:", p_low, p_high)
print("GT range:", gt.min(), gt.max())
print("Comparison range:", comp.min(), comp.max())

print("GT shape:", gt.shape)
print("range:", gt.min(), gt.max())

voxel_xy = 3.45 # µm
voxel_z  = 10     # µm

gt = gt.astype(np.float32)
# 1. PSF von PSFmodels

print("Calculating PSFs...")

"""
nx (int):       XY size of output PSF in pixels, must be odd.
dxy (float):    pixel size in sample space (microns) [default: 0.05]
pz (float):     depth of point source relative to coverslip (in microns) [default: 0]
ti0 (float):    working distance of the objective (microns) [default: 150.0]
ni0 (float):    immersion medium refractive index, design value [default: 1.515]
ni (float):     immersion medium refractive index, experimental value [default: 1.515]
tg0 (float):    coverslip thickness, design value (microns) [default: 170.0]
tg (float):     coverslip thickness, experimental value (microns) [default: 170.0]
ng0 (float):    coverslip refractive index, design value [default: 1.515]
ng (float):     coverslip refractive index, experimental value [default: 1.515]
ns (float):     sample refractive index [default: 1.47]
wvl (float):    emission wavelength (microns) [default: 0.6]
NA (float):     numerical aperture [default: 1.4]
"""

"""Simlulate a total system psf with orthogonal illumination & detection.

(e.g. SPIM)

Parameters
----------
nx : int, optional
    XY size of output PSF in pixels, must be odd. Defaults to 127.
nz : int, optional
    Z size of output PSF in pixels, must be odd. Defaults to 127.
dxy : float, optional
    XY Pixel size in sample space (microns). Defaults to 0.05.
dz : float, optional
    Z step size of PSF in sample space. Defaults to 0.05
pz : int, optional
    Depth of point source relative to coverslip in microns. Defaults to 0.
z_offset : int, optional
    Defocus between the axial position of the excitation and the detection plane,
    with respect to the detection lens. Defaults to 0.
x_offset : int, optional
    Mismatch between the focal point of the excitation beam and the point source,
    along the propogation direction of the excitation beam. Defaults to 0.
ex_wvl : float, optional
    Emission wavelength in microns. Defaults to 0.488.
em_wvl : float, optional
    Emission wavelength in microns. Defaults to 0.525.
ex_params : dict, optional
    Microscope parameters dict for excitation. See optional keys below.
em_params : dict, optional
    Microscope parameters dict for emission. See optional keys below.
psf_func : str, optional
    The psf model to use.  Can be any of
    {'vectorial', 'scalar', or 'microscpsf'}.  Where 'microscpsf' uses the
    `gLXYZFocalScan` function from MicroscPSF-Py (if installed). Defaults to
    "vectorial".

valid params (all floats unless stated, all distances in microns):
    NA:  Numerical Aperture. Defaults to 0.4 for excitation and 1.1 for emission
    ni0: Immersion medium RI design value. Defaults to 1.33 ni:  Immersion
    medium RI experimental value. Defaults to 1.33 ns:  Specimen refractive RI.
    Defaults to 1.33 tg:  Coverslip thickness experimental value. Defaults to 0
    (water immersion) tg0: Coverslip thickness design value. Defaults to 0
    (water immersion) ti0: Working distance (immersion medium thickness) design
    value.
            Defaults to 150
    ng0: Coverslip RI design value. Defaults to 1.515 ng:  Coverslip RI
    experimental value. Defaults to 1.515

Raises
------
    ImportError: If `psf_func` == 'microscpsf' and MicroscPSF-Py cannot be imported
    ValueError: If `psf_func` is not one of {'vectorial', 'scalar', or 'microscpsf'}

Returns
-------
    3-tuple of np.ndarrays:  ex_psf, em_psf, total_system_psf
"""
water_lens = {
    'ni0': 1.52, # immersion medium RI design value 1.52
    'ni': 1.52,  # immersion medium RI experimental value 1.52
    'ns': 1.35,  # specimen refractive index 1.35
    'tg': 0, # microns, coverslip thickness 0
    'tg0': 0 # microns, coverslip thickness design value 0 
}

ex_lens = {**water_lens, 'NA': 0.1}#0.007
em_lens = {**water_lens, 'NA': 0.15}#0.01
ex_wvl = 0.561 #0.561
em_wvl = 0.692 #0.692

dxy = voxel_xy
dz = voxel_z
nx = 101
nz = 101
# mismatch between the focal point of the excitation beam
# and the point source, along the propogation direction
# of the excitation beam
x_offset = 0

# mismatch between the axial position of the excitation
# and the detection plane, with respect to the detection lens
z_offset = 0

# The psf model to use
# can be any of {'vectorial', 'scalar', or 'microscpsf'}
func = 'vectorial'

# the main function
depths = np.linspace(185, 185+z_size, 24)
#scattering factor that is new and added by me
scattering_factor = 0
psfs = []

# ----------------------------------------------------------
# 1. DEFINE OVERSAMPLING PARAMETERS
# ----------------------------------------------------------
# The oversample factor defines how many fine sub-pixels 
# make up one real physical pixel along one axis.
# Must be an odd number to keep the PSF centered perfectly.
oversample_factor = 7 

# Calculate the fine resolution grid
fine_dxy = voxel_xy / oversample_factor
fine_dz  = voxel_z / oversample_factor

# Scale up the grid dimensions correspondingly
fine_nx = nx * oversample_factor
fine_nz = nz * oversample_factor

print(f"Original voxel size: Z={voxel_z:.3f}, XY={voxel_xy:.3f}")
print(f"Fine grid voxel size: Z={fine_dz:.3f}, XY={fine_dxy:.3f}")

# ----------------------------------------------------------
# 2. GENERATE AND BIN PSFs
# ----------------------------------------------------------
psfs = []

for depth in depths:
    
    # Step A: Compute the PSF on the highly resolved optical grid
    # This captures all fine diffraction rings without aliasing
    ex_psf, em_psf, fine_psf_depth = psfm.tot_psf(
        nx=fine_nx, 
        nz=fine_nz, 
        dxy=fine_dxy, 
        dz=fine_dz, 
        pz=depth * voxel_z,
        x_offset=x_offset, 
        z_offset=z_offset,
        ex_wvl=ex_wvl, 
        em_wvl=em_wvl,
        ex_params=ex_lens, 
        em_params=em_lens,
        psf_func=func
    )
    
    # Step B: Physical camera pixel integration (Binning)
    # We simulate the camera pixel area by summing up the fine sub-pixels
    # block_size represents the physical dimensions of one coarse camera pixel
    coarse_psf = block_reduce(
        fine_psf_depth, 
        block_size=(oversample_factor, oversample_factor, oversample_factor), 
        func=np.sum
    )
    
    # Step C: Normalize the PSF to ensure energy conservation
    # The sum of all values in the PSF must be 1 so it doesn't artificially 
    # brighten or darken the image during convolution.
    coarse_psf = coarse_psf / coarse_psf.sum()
    
    psfs.append(coarse_psf)


# 2. Optical blur
optical = np.zeros_like(gt)
z_max = gt.shape[0]

print("Starte tiefenabhängige Faltung (dies kann einige Minuten dauern)...")
print(len(psfs))
for z in range(z_max):
    # 1. Passende 3D-PSF für die aktuelle Tiefe z finden
    idx = np.argmin(np.abs((depths-185) - z))
    print(idx)
    psf_3d = psfs[idx]
    
    pz = psf_3d.shape[0]
    half_pz = pz // 2

    # 2. Das Licht der aktuellen Schicht gt[z] breitet sich axial aus.
    # Wir iterieren durch die Z-Ebenen der PSF und verteilen das gefaltete Licht.
    for dz_psf in range(pz):
        # Ziel-Schicht im Ausgabe-Volumen berechnen
        # (dz_psf - half_pz) zentriert die PSF auf die aktuelle Schicht z
        out_z = z + (dz_psf - half_pz)
        
        # Nur aufaddieren, wenn wir uns innerhalb der Volumengrenzen befinden
        if 0 <= out_z < z_max:
            # 2D-Faltung der Objekt-Schicht mit der aktuellen PSF-Schicht
            blur_contribution = fftconvolve(
                gt[z],
                psf_3d[dz_psf],
                mode="same"
            )
            # Je tiefer die Schicht (out_z), desto stärker der Blur
            sigma = out_z * scattering_factor
            
            if sigma > 0:
                blur_contribution = gaussian_filter(blur_contribution, sigma=sigma)
            # Auf die Zielschicht akkumulieren
            optical[out_z] += blur_contribution

    # Kurzer Fortschritts-Tracker
    if (z + 1) % 10 == 0:
        print(f"Schicht {z+1}/{z_max} verarbeitet...")

print("Faltung abgeschlossen.")
#help dont know what the hell
truth_space = ShapeScaleSpace(
    shape=gt.shape,
    scale=(voxel_z,voxel_xy,voxel_xy)
)
optical = xr.DataArray(
    optical[np.newaxis],
    dims=[Axis.C, Axis.Z, Axis.Y, Axis.X],
    coords={Axis.C: ["FITC"]},
)

optical.attrs["space"] = truth_space

# 3. LSFM voxel anisotropy
print("respacing")
space = ShapeScaleSpace(
    shape=(z_size,y_size,x_size),
    scale=(voxel_z,voxel_xy,voxel_xy)
)

sampled = space.rescale(optical)

sampled = sampled / sampled.max() #renormalized 


# 4. Camera
print("camera")
camera = ms.CameraCCD(
    read_noise=3.0,
    dark_current=0.1
)

measurement = camera.render(
    sampled*5000,
    exposure_ms=100
)
degraded = np.asarray(
    measurement.squeeze()
)
print(
    "degraded:",
    degraded.shape,
)
# ==========================================================
# SAVE ALL STAGES FOR VISUALIZATION
# ==========================================================

gt_stage = gt

optical_stage = optical.squeeze().values

sampled_stage = sampled.squeeze().values

camera_stage = degraded

stages = [
    ("Ground Truth", gt_stage),
    ("Optical Blur", optical_stage),
    ("Anisotropic Sampling", sampled_stage),
    ("Camera Noise", camera_stage),
    ("Comparison", comp)
]
fig, axes = plt.subplots(2, 5, figsize=(18,8))

for name, vol in stages:
    print(
        name,
        vol.shape,
        vol.dtype,
        vol.min(),
        vol.max()
    )

for col, (title, vol) in enumerate(stages):

    z = vol.shape[0] -1
    y = vol.shape[1] // 2

    axes[0, col].imshow(
    vol[z],
    cmap="gray",
)
    axes[0, col].set_title(title)
    axes[0, col].axis("off")

    axes[1, col].imshow(
        vol[:, y, :],
        cmap="gray",
        extent=[
            0,
            vol.shape[2]*voxel_xy,
            vol.shape[0]*voxel_z,
            0
        ],
        aspect="equal",
    )
    axes[1, col].axis("off")

axes[0,0].set_ylabel("XY")
axes[1,0].set_ylabel("XZ")

plt.tight_layout()
plt.show()


viewer = napari.Viewer()

viewer.add_image(
    gt,
    name="Normalized GT",
    colormap="gray"
)


viewer.add_image(
    degraded,
    name="Microsim degradation",
    colormap="gray"
)

napari.run()