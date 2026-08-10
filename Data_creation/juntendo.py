import napari
import tifffile

path = "/home/rishabh/Desktop/real_data/20260723072207/20250822_Lung6㎜_BA-ANP_all-mini_Pseudo_HE.tif"
import tifffile
import xml.etree.ElementTree as ET

path = "/home/rishabh/Desktop/real_data/20260723072207/20250822_Lung6㎜_BA-ANP_all-mini_Pseudo_HE.tif"


with tifffile.TiffFile(path) as tif:

    print("="*60)
    print("BASIC TIFF INFO")
    print("="*60)

    print("Number of pages:", len(tif.pages))

    for i, series in enumerate(tif.series):
        print(f"\nSeries {i}")
        print("  Axes :", series.axes)
        print("  Shape:", series.shape)
        print("  Dtype:", series.dtype)


    print("\n" + "="*60)
    print("IMAGEJ METADATA")
    print("="*60)

    print(tif.imagej_metadata)


    print("\n" + "="*60)
    print("OME METADATA")
    print("="*60)

    if tif.ome_metadata:
        print(tif.ome_metadata[:2000])  # nur Anfang anzeigen
    else:
        print("No OME metadata found")


    print("\n" + "="*60)
    print("TIFF TAGS (FIRST PAGE)")
    print("="*60)

    page = tif.pages[0]

    important_tags = [
        "ImageWidth",
        "ImageLength",
        "BitsPerSample",
        "SamplesPerPixel",
        "XResolution",
        "YResolution",
        "ResolutionUnit",
        "Software",
        "ImageDescription"
    ]

    for tag in page.tags.values():
        if tag.name in important_tags:
            print(f"{tag.name}: {tag.value}")


    print("\n" + "="*60)
    print("ALL TAG NAMES")
    print("="*60)

    for tag in page.tags.values():
        print(tag.name)


    print("\n" + "="*60)
    print("PAGE INFO")
    print("="*60)

    print("Shape:", page.shape)
    print("dtype:", page.dtype)

img = tifffile.imread(path)

print(img.shape)

# Channel trennen
channel_1 = img[:, 0, :, :]
channel_2 = img[:, 1, :, :]

viewer = napari.Viewer()

viewer.add_image(
    channel_1,
    scale=(10, 3.45, 3.45),
    name="Channel 1 (H)",
    gamma=0.5
)

viewer.add_image(
    channel_2,
    scale=(10, 3.45, 3.45),
    name="Channel 2 (E)",
    gamma=0.5
)

napari.run()