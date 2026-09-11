import h5py
import napari

print("Lade GT + Inference aus zwei H5-Dateien...")

viewer = napari.Viewer(ndisplay=3)


def add_layers_from_file(path, model_name, load_gt=True):
    with h5py.File(path, "r") as f:
        for key in f.keys():

            is_gt = "GT" in key
            is_interp = (
                "interp" in key.lower()
            )  # Prüfen, ob es der Interpolation-Channel ist

            if is_gt and not load_gt:
                continue

            colormap = "pink" if "E" in key else "blue"

            # --- Namensgenerierung ---
            if is_gt:
                # GT bleibt unverändert
                layer_name = key
            elif is_interp:
                # Interp bleibt ebenfalls unverändert (z.B. "Interp H")
                layer_name = key
            else:
                # Nur die echten Predictions bekommen den Modellnamen verpasst
                if "Pred" in key:
                    layer_name = key.replace("Pred", f"{model_name} Pred")
                else:
                    layer_name = f"{model_name} Pred {key}"

            viewer.dims.axis_labels = ["Z", "Y", "X"]
            voxel_size = (0.896, 0.896, 0.896)
            viewer.scale_bar.visible = True
            viewer.scale_bar.unit = "µm"
            viewer.add_image(
                f[key][:],
                name=layer_name,
                rendering="iso",
                colormap=colormap,
                opacity=0.6,
                iso_threshold=0.2,
            )


# File 1: GT + RepaintNet
add_layers_from_file(
    "inference_repaint_patch_400.h5", model_name="RepaintNet", load_gt=True
)

# File 2: DenseNet only inference
add_layers_from_file(
    "inference_densenet_patch_400.h5", model_name="DenseNet", load_gt=False
)

print("Napari erfolgreich gestartet!")
napari.run()
