import numpy as np
import json

PSF_FILE = "depth_dependent_psfs.npy"
FRACTION = 0.999

psfs = np.load(PSF_FILE)

print("PSF shape:", psfs.shape)
# expacts: (depth, z, y, x)


def effective_halo(psf, fraction=0.999):
    psf = psf.astype(np.float64)
    psf /= psf.sum()

    center = np.array(psf.shape) // 2

    # Energie entlang jeder Achse
    ez = psf.sum(axis=(1, 2))
    ey = psf.sum(axis=(0, 2))
    ex = psf.sum(axis=(0, 1))

    def get_radius(e, c):
        target = e.sum() * fraction

        for r in range(max(c, len(e) - c)):
            lo = max(0, c - r)
            hi = min(len(e), c + r + 1)

            if e[lo:hi].sum() >= target:
                return r

        return max(c, len(e) - c - 1)

    return (
        get_radius(ez, center[0]),
        get_radius(ey, center[1]),
        get_radius(ex, center[2]),
    )


halos = np.array([effective_halo(psf, FRACTION) for psf in psfs])

print("\nEffective halo for all depth-dependent PSFs:")
print("Z:", halos[:, 0])
print("Y:", halos[:, 1])
print("X:", halos[:, 2])

print("\nMAXIMUM HALO:")
print(f"halo_z = {halos[:, 0].max()}")
print(f"halo_y = {halos[:, 1].max()}")
print(f"halo_x = {halos[:, 2].max()}")

print("\nMaximum halo tuple (Z,Y,X):",
      tuple(halos.max(axis=0)))