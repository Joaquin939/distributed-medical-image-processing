
import ctypes

import numpy as np

from processor import lib


def test_kernels():

    rng = np.random.default_rng(42)

    dimensions = [
        (1, 1),
        (3, 3),
        (127, 384),
        (512, 512),
        (1024, 2048)
    ]

    thread_counts = [1, 2, 4]

    max_normalization_error = 0.0
    max_gaussian_error = 0.0
    passed = True

    print("===== KERNEL CORRECTNESS TEST =====")

    for height, width in dimensions:

        image = rng.integers(
            0,
            256,
            size=(height, width),
            dtype=np.uint8
        )

        # Independent NumPy normalization
        reference_normalized = (
            image.astype(np.float64) / 255.0
        )

        # Independent Gaussian reference
        reference_filtered = reference_normalized.copy()

        a = reference_normalized

        reference_filtered[1:-1, 1:-1] = (
            a[:-2, :-2]
            + 2 * a[:-2, 1:-1]
            + a[:-2, 2:]
            + 2 * a[1:-1, :-2]
            + 4 * a[1:-1, 1:-1]
            + 2 * a[1:-1, 2:]
            + a[2:, :-2]
            + 2 * a[2:, 1:-1]
            + a[2:, 2:]
        ) / 16.0

        for threads in thread_counts:

            normalized = np.empty(
                image.shape,
                dtype=np.float32
            )

            filtered = np.empty(
                image.shape,
                dtype=np.float32
            )

            lib.normalize_image(
                image.ctypes.data_as(
                    ctypes.POINTER(ctypes.c_uint8)
                ),
                normalized.ctypes.data_as(
                    ctypes.POINTER(ctypes.c_float)
                ),
                width,
                height,
                threads
            )

            lib.gaussian_filter(
                normalized.ctypes.data_as(
                    ctypes.POINTER(ctypes.c_float)
                ),
                filtered.ctypes.data_as(
                    ctypes.POINTER(ctypes.c_float)
                ),
                width,
                height,
                threads
            )

            normalization_error = float(
                np.max(
                    np.abs(
                        normalized - reference_normalized
                    )
                )
            )

            gaussian_error = float(
                np.max(
                    np.abs(
                        filtered - reference_filtered
                    )
                )
            )

            max_normalization_error = max(
                max_normalization_error,
                normalization_error
            )

            max_gaussian_error = max(
                max_gaussian_error,
                gaussian_error
            )

            valid = (
                normalization_error <= 1e-6
                and gaussian_error <= 1e-6
            )

            passed = passed and valid

            status = "PASSED" if valid else "FAILED"

            print(
                f"{width}x{height}, "
                f"Threads={threads}, "
                f"Normalization={normalization_error:.3e}, "
                f"Gaussian={gaussian_error:.3e}, "
                f"{status}"
            )

    print("\n===== FINAL RESULTS =====")

    print(
        f"Maximum normalization error: "
        f"{max_normalization_error:.10e}"
    )

    print(
        f"Maximum Gaussian error: "
        f"{max_gaussian_error:.10e}"
    )

    if passed:
        print("ALL KERNEL TESTS PASSED")
    else:
        print("KERNEL VALIDATION FAILED")
        raise SystemExit(1)


if __name__ == "__main__":
    test_kernels()
