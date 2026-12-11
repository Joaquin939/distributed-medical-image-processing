
import ctypes
import time
from pathlib import Path

import numpy as np
from PIL import Image


DATA_DIR = Path("data/chest_xray")
TARGET_SIZE = (512, 512)

LIB_PATH = Path(__file__).resolve().parent / "libkernels.dylib"
lib = ctypes.CDLL(str(LIB_PATH))


# C function argument types
uint8_ptr = ctypes.POINTER(ctypes.c_uint8)
float_ptr = ctypes.POINTER(ctypes.c_float)

lib.normalize_image.argtypes = [
    uint8_ptr,
    float_ptr,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int
]

lib.normalize_image.restype = None

lib.gaussian_filter.argtypes = [
    float_ptr,
    float_ptr,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int
]

lib.gaussian_filter.restype = None


def get_images():
    return sorted(DATA_DIR.rglob("*.jpeg"))


def process_image(path, output_dir, threads=1):

    if threads < 1:
        raise ValueError("threads must be at least 1")

    start = time.perf_counter()

    # 1. Load image and convert to grayscale
    with Image.open(path) as img:
        grayscale = img.convert("L")
        original = np.ascontiguousarray(
            grayscale, dtype=np.uint8
        )

    height, width = original.shape

    # 2. Allocate output arrays
    normalized = np.empty(
        (height, width), dtype=np.float32
    )

    filtered = np.empty(
        (height, width), dtype=np.float32
    )

    # 3. Intensity normalization using C
    lib.normalize_image(
        original.ctypes.data_as(uint8_ptr),
        normalized.ctypes.data_as(float_ptr),
        width,
        height,
        threads
    )

    # 4. Gaussian filtering using C
    lib.gaussian_filter(
        normalized.ctypes.data_as(float_ptr),
        filtered.ctypes.data_as(float_ptr),
        width,
        height,
        threads
    )

    # 5. Metadata and technical quality control
    metadata = {
        "filename": str(path.relative_to(DATA_DIR)),
        "original_width": width,
        "original_height": height,
        "pixel_count": width * height,
        "file_size_bytes": path.stat().st_size,
        "mean_intensity": float(np.mean(filtered)),
        "std_intensity": float(np.std(filtered)),
        "min_intensity": float(np.min(filtered)),
        "max_intensity": float(np.max(filtered)),
        "valid": bool(
            np.isfinite(filtered).all()
            and filtered.min() >= 0
            and filtered.max() <= 1
        )
    }

    # 6. Convert back to 8-bit grayscale
    processed = np.rint(
        np.clip(filtered, 0, 1) * 255
    ).astype(np.uint8)

    result = Image.fromarray(processed)

    # 7. Resize
    result = result.resize(
        TARGET_SIZE,
        Image.Resampling.LANCZOS
    )

    # 8. Save processed image
    relative_path = path.relative_to(DATA_DIR)

    output_path = (
        Path(output_dir) / relative_path
    ).with_suffix(".png")

    output_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    result.save(output_path)

    metadata["output_width"] = TARGET_SIZE[0]
    metadata["output_height"] = TARGET_SIZE[1]
    metadata["processing_time_s"] = (
        time.perf_counter() - start
    )

    return metadata
