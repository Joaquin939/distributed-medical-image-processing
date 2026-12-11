
from pathlib import Path
from PIL import Image
import numpy as np

DATA_DIR = Path("data/chest_xray")

images = sorted(DATA_DIR.rglob("*.jpeg"))

widths = []
heights = []
pixels = []
sizes = []
invalid = []

for path in images:
    try:
        with Image.open(path) as img:
            img.load()

            width, height = img.size

            widths.append(width)
            heights.append(height)
            pixels.append(width * height)
            sizes.append(path.stat().st_size)

    except Exception as error:
        invalid.append((path, str(error)))

print("\n===== DATASET ANALYSIS =====")

print(f"Total images: {len(images)}")
print(f"Valid images: {len(widths)}")
print(f"Invalid images: {len(invalid)}")

if widths:
    print("\nImage dimensions:")
    print(f"Minimum width: {min(widths)} px")
    print(f"Maximum width: {max(widths)} px")
    print(f"Average width: {np.mean(widths):.2f} px")

    print(f"Minimum height: {min(heights)} px")
    print(f"Maximum height: {max(heights)} px")
    print(f"Average height: {np.mean(heights):.2f} px")

    print("\nPixel count:")
    print(f"Minimum: {min(pixels):,}")
    print(f"Maximum: {max(pixels):,}")
    print(f"Average: {np.mean(pixels):,.2f}")
    print(f"Standard deviation: {np.std(pixels):,.2f}")
    print(f"Max/min ratio: {max(pixels) / min(pixels):.2f}x")

    print("\nFile sizes:")
    print(f"Minimum: {min(sizes) / 1024:.2f} KB")
    print(f"Maximum: {max(sizes) / 1024:.2f} KB")
    print(f"Average: {np.mean(sizes) / 1024:.2f} KB")

if invalid:
    print("\nInvalid images:")
    for path, error in invalid:
        print(f"{path}: {error}")
