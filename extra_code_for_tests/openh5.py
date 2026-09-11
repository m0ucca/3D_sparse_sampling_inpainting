import h5py
import napari

print("Lade alle 4 Layer aus der H5-Datei...")

# Öffne den 3D-Viewer
viewer = napari.Viewer(ndisplay=3)

# Lese die Datei aus und füge die Layer mit den alten Einstellungen hinzu
with h5py.File(
    "/media/rishabh/SSD_1/Data_Pathology_3D/results/c026_B_subvol_006.h5", "r"
) as f:
    for key in f.keys():
        # Wähle die Farbe basierend auf dem Layernamen (H = blau, E = pink)
        colormap = "pink" if "E" in key else "blue"

        viewer.add_image(
            f[key][:],
            name=key,
            rendering="iso",
            colormap=colormap,
            opacity=0.6,
            iso_threshold=0.2,
        )

print("Napari erfolgreich gestartet!")
napari.run()
