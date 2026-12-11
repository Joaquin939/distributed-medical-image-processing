
import csv
import time
from pathlib import Path

import numpy as np
from PIL import Image


BASELINE = Path("results/sequential")

IMPLEMENTATIONS = [
    Path("results/mpi_static"),
    Path("results/mpi_dynamic")
]

EXPECTED_IMAGES = 5856
EXPECTED_SIZE = (512, 512)


def get_image_paths(directory):

    return {
        path.relative_to(directory): path
        for path in directory.rglob("*.png")
    }


def read_metadata(path):

    with open(path, newline="") as file:
        rows = list(csv.DictReader(file))

    records = {
        row["filename"]: row
        for row in rows
    }

    if len(rows) != len(records):
        raise ValueError(f"Duplicate filenames in {path}")

    return records


def compare_metadata(baseline, candidate):

    baseline_records = read_metadata(
        baseline / "metadata.csv"
    )

    candidate_records = read_metadata(
        candidate / "metadata.csv"
    )

    if (
        len(baseline_records) != EXPECTED_IMAGES
        or len(candidate_records) != EXPECTED_IMAGES
        or baseline_records.keys() != candidate_records.keys()
    ):
        print("Metadata filenames or counts do not match")
        return False

    mismatches = 0

    for filename, baseline_row in baseline_records.items():

        candidate_row = candidate_records[filename]

        # Processing time is expected to differ.
        baseline_values = {
            key: value
            for key, value in baseline_row.items()
            if key != "processing_time_s"
        }

        candidate_values = {
            key: value
            for key, value in candidate_row.items()
            if key != "processing_time_s"
        }

        if (
            baseline_values != candidate_values
            or baseline_row.get("valid") != "True"
            or candidate_row.get("valid") != "True"
        ):
            mismatches += 1

    print(f"Metadata records: {len(candidate_records)}")
    print(f"Metadata mismatches: {mismatches}")

    return mismatches == 0


def validate_implementation(baseline, candidate):

    print(f"\n===== VALIDATING {candidate.name.upper()} =====")

    baseline_images = get_image_paths(
        baseline / "images"
    )

    candidate_images = get_image_paths(
        candidate / "images"
    )

    missing = baseline_images.keys() - candidate_images.keys()
    extra = candidate_images.keys() - baseline_images.keys()

    print(f"Baseline images: {len(baseline_images)}")
    print(f"Candidate images: {len(candidate_images)}")
    print(f"Missing images: {len(missing)}")
    print(f"Extra images: {len(extra)}")

    common = sorted(
        baseline_images.keys() & candidate_images.keys()
    )

    identical = 0
    different = 0
    invalid_dimensions = 0
    max_difference = 0

    for index, filename in enumerate(common, start=1):

        with Image.open(baseline_images[filename]) as image:
            baseline_size = image.size
            baseline_array = np.array(image)

        with Image.open(candidate_images[filename]) as image:
            candidate_size = image.size
            candidate_array = np.array(image)

        if (
            baseline_size != EXPECTED_SIZE
            or candidate_size != EXPECTED_SIZE
            or baseline_array.shape != candidate_array.shape
        ):
            invalid_dimensions += 1
            continue

        difference = np.abs(
            baseline_array.astype(np.int32)
            - candidate_array.astype(np.int32)
        )

        max_difference = max(
            max_difference,
            int(difference.max())
        )

        if np.array_equal(baseline_array, candidate_array):
            identical += 1
        else:
            different += 1

        if index % 1000 == 0:
            print(f"Compared {index}/{len(common)} images")

    metadata_valid = compare_metadata(
        baseline,
        candidate
    )

    print(f"Identical images: {identical}")
    print(f"Different images: {different}")
    print(f"Invalid dimensions: {invalid_dimensions}")
    print(f"Maximum pixel difference: {max_difference}")

    passed = (
        len(baseline_images) == EXPECTED_IMAGES
        and len(candidate_images) == EXPECTED_IMAGES
        and len(missing) == 0
        and len(extra) == 0
        and identical == EXPECTED_IMAGES
        and different == 0
        and invalid_dimensions == 0
        and max_difference == 0
        and metadata_valid
    )

    print(f"Validation: {'PASSED' if passed else 'FAILED'}")

    return passed


def main():

    start = time.perf_counter()

    print("===== CORRECTNESS VALIDATION =====")

    results = []

    for implementation in IMPLEMENTATIONS:

        passed = validate_implementation(
            BASELINE,
            implementation
        )

        results.append(passed)

    elapsed = time.perf_counter() - start

    print("\n===== FINAL VALIDATION =====")

    for implementation, passed in zip(
        IMPLEMENTATIONS,
        results
    ):

        status = "PASSED" if passed else "FAILED"

        print(f"{implementation.name}: {status}")

    print(f"Validation time: {elapsed:.4f} s")

    if all(results):
        print("ALL VALIDATIONS PASSED")
    else:
        print("VALIDATION FAILED")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
