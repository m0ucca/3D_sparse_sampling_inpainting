from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import imageio.v2 as imageio
import numpy as np
import re

# =====================================================
# ANPASSEN
# =====================================================

# Hauptordner mit allen Layer-Ordnern
root_folder = Path(
    "/home/rishabh/Desktop/3D_sparse_sampling_inpainting/inference/c002_B_subvol_006"
)
#"/home/rishabh/Desktop/3D_sparse_sampling_inpainting/Data_creation/c002_B_subvol_006_sparse5"
seconds_per_frame = 0.2
fps = 1 / seconds_per_frame

font_size = 200
font_path = "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"

# =====================================================

font = ImageFont.truetype(font_path, font_size)

# Alle Unterordner durchgehen
for image_folder in sorted(root_folder.iterdir()):

    if not image_folder.is_dir():
        continue

    images = sorted(image_folder.glob("*.png"))

    if len(images) == 0:
        continue

    print(f"\nProcessing {image_folder.name}")

    # ------------------------------------------
    # Bildgröße bestimmen
    # ------------------------------------------

    first = Image.open(images[0]).convert("RGB")
    width, height = first.size

    # H264 benötigt gerade Zahlen
    out_width = width if width % 2 == 0 else width + 1
    out_height = height if height % 2 == 0 else height + 1

    # Quadrat für Countervideo
    counter_size = max(out_width, out_height)

    image_video = root_folder / f"{image_folder.name}.mp4"
    counter_video = root_folder / f"{image_folder.name}_z_counter.mp4"

    writer_images = imageio.get_writer(
        image_video,
        fps=fps,
        codec="libx264",
        macro_block_size=1
    )

    writer_counter = imageio.get_writer(
        counter_video,
        fps=fps,
        codec="libx264",
        macro_block_size=1
    )

    for img_path in images:

        # =====================================================
        # Bildvideo
        # =====================================================

        img = Image.open(img_path).convert("RGB")

        if img.size != (out_width, out_height):

            padded = Image.new(
                "RGB",
                (out_width, out_height),
                color="black"
            )

            padded.paste(img, (0, 0))
            img = padded

        writer_images.append_data(np.asarray(img))

        # =====================================================
        # Countervideo
        # =====================================================

        canvas = Image.new(
            "RGB",
            (counter_size, counter_size),
            color="white"
        )

        draw = ImageDraw.Draw(canvas)

        match = re.search(r"_z(\d+)", img_path.stem)

        if match:
            true_z = int(match.group(1))
        else:
            true_z = 0

        text = f"z = {true_z}"

        bbox = draw.textbbox((0, 0), text, font=font)

        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]

        x = (counter_size - tw) // 2
        y = (counter_size - th) // 2

        draw.text(
            (x, y),
            text,
            fill="black",
            font=font,
        )

        writer_counter.append_data(np.asarray(canvas))

    writer_images.close()
    writer_counter.close()

    print(f"  ✓ {image_video.name}")
    print(f"  ✓ {counter_video.name}")

print("\nAlle Videos wurden erstellt.")