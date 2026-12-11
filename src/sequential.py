
import argparse
import csv
import time
from pathlib import Path

from processor import get_images, process_image


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    args = parser.parse_args()

    images = get_images()

    if args.limit is not None:
        images = images[:args.limit]

    if not images:
        raise RuntimeError("No images found")

    output_dir = Path("results/sequential/images")

    metadata_path = Path(
        "results/sequential/metadata.csv"
    )

    metadata_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    records = []

    print("===== SEQUENTIAL PROCESSING =====")
    print(f"Total images: {len(images)}")
    print("MPI processes: 1")
    print("OpenMP threads: 1")

    start = time.perf_counter()

    for i, path in enumerate(images, start=1):

        metadata = process_image(
            path,
            output_dir,
            threads=1
        )

        records.append(metadata)

        if i % 100 == 0 or i == len(images):
            print(f"Processed: {i}/{len(images)}")

    with open(metadata_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=records[0].keys()
        )

        writer.writeheader()
        writer.writerows(records)

    elapsed = time.perf_counter() - start

    valid = sum(record["valid"] for record in records)

    print("\n===== RESULTS =====")
    print(f"Processed images: {len(records)}")
    print(f"Valid images: {valid}")
    print(f"Invalid images: {len(records) - valid}")
    print(f"Execution time: {elapsed:.4f} s")
    print(f"Throughput: {len(records) / elapsed:.2f} images/s")
    print(f"Metadata: {metadata_path}")
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()
