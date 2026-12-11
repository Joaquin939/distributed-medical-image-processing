
import argparse
import csv
import time
from pathlib import Path

from mpi4py import MPI
from processor import get_images, process_image


def main():

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=1
    )

    args = parser.parse_args()

    if args.threads < 1:
        parser.error("--threads must be at least 1")

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    output_dir = Path("results/mpi_static/images")
    metadata_path = Path("results/mpi_static/metadata.csv")

    if rank == 0:

        images = get_images()

        if args.limit is not None:
            images = images[:args.limit]

        total_images = len(images)

        if total_images == 0:
            comm.Abort(1)

        metadata_path.parent.mkdir(
            parents=True, exist_ok=True
        )

        print("===== MPI STATIC PROCESSING =====")
        print(f"Total images: {total_images}")
        print(f"MPI processes: {size}")
        print(f"OpenMP threads per process: {args.threads}")

    else:
        images = None

    comm.Barrier()
    start = MPI.Wtime()

    # Divide images into contiguous blocks
    if rank == 0:

        base = total_images // size
        remainder = total_images % size

        chunks = []
        offset = 0

        for i in range(size):

            count = base + (1 if i < remainder else 0)

            chunks.append(
                images[offset:offset + count]
            )

            offset += count

    else:
        chunks = None

    # Distribute images
    local_images = comm.scatter(chunks, root=0)

    local_records = []

    local_start = time.perf_counter()

    # Process local images
    for path in local_images:

        metadata = process_image(
            path,
            output_dir,
            threads=args.threads
        )

        local_records.append(metadata)

    local_elapsed = time.perf_counter() - local_start

    local_stats = {
        "rank": rank,
        "images": len(local_records),
        "pixels": sum(
            record["pixel_count"]
            for record in local_records
        ),
        "time": local_elapsed
    }

    # Gather metadata and process statistics
    all_records = comm.gather(local_records, root=0)
    all_stats = comm.gather(local_stats, root=0)

    if rank == 0:

        records = [
            record
            for group in all_records
            for record in group
        ]

        records.sort(key=lambda record: record["filename"])

        with open(metadata_path, "w", newline="") as file:

            writer = csv.DictWriter(
                file,
                fieldnames=records[0].keys()
            )

            writer.writeheader()
            writer.writerows(records)

        elapsed = MPI.Wtime() - start

        valid = sum(
            record["valid"] for record in records
        )

        print("\n===== PROCESS STATISTICS =====")

        for stats in all_stats:

            print(
                f"Rank {stats['rank']}: "
                f"{stats['images']} images, "
                f"{stats['pixels']:,} pixels, "
                f"{stats['time']:.4f} s"
            )

        max_time = max(
            stats["time"] for stats in all_stats
        )

        avg_time = sum(
            stats["time"] for stats in all_stats
        ) / size

        balance = (
            avg_time / max_time * 100
            if max_time > 0 else 0
        )

        print("\n===== RESULTS =====")
        print(f"Processed images: {len(records)}")
        print(f"Valid images: {valid}")
        print(f"Invalid images: {len(records) - valid}")
        print(f"Execution time: {elapsed:.4f} s")
        print(f"Throughput: {len(records) / elapsed:.2f} images/s")
        print(f"Load balance: {balance:.2f}%")
        print(f"Metadata: {metadata_path}")
        print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()
