
import argparse
import csv
import time
from pathlib import Path

from mpi4py import MPI
from processor import get_images, process_image


WORK = 1
RESULT = 2
STOP = 3


def main():

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    parser = argparse.ArgumentParser()

    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)

    args = parser.parse_args()

    if size < 2:
        parser.error("At least 2 MPI processes are required")

    if args.threads < 1:
        parser.error("--threads must be at least 1")

    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    output_dir = Path("results/mpi_dynamic/images")
    metadata_path = Path("results/mpi_dynamic/metadata.csv")

    if rank == 0:

        images = get_images()

        if args.limit is not None:
            images = images[:args.limit]

        if not images:
            comm.Abort(1)

        metadata_path.parent.mkdir(
            parents=True, exist_ok=True
        )

        print("===== MPI DYNAMIC PROCESSING =====")
        print(f"Total images: {len(images)}")
        print(f"MPI processes: {size}")
        print(f"Workers: {size - 1}")
        print(f"OpenMP threads per worker: {args.threads}")
        print(f"Batch size: {args.batch_size}")

    comm.Barrier()
    start = MPI.Wtime()

    # Manager process
    if rank == 0:

        records = []
        next_index = 0
        active_workers = 0

        stats = {
            worker: {
                "images": 0,
                "pixels": 0,
                "time": 0.0,
                "batches": 0
            }
            for worker in range(1, size)
        }

        # Initial work distribution
        for worker in range(1, size):

            if next_index < len(images):

                batch = images[
                    next_index:next_index + args.batch_size
                ]

                comm.send(batch, dest=worker, tag=WORK)

                next_index += len(batch)
                active_workers += 1

            else:
                comm.send(None, dest=worker, tag=STOP)

        # Receive results and distribute remaining work
        while active_workers > 0:

            status = MPI.Status()

            result = comm.recv(
                source=MPI.ANY_SOURCE,
                tag=RESULT,
                status=status
            )

            worker = status.Get_source()

            records.extend(result["records"])

            stats[worker]["images"] += len(result["records"])
            stats[worker]["pixels"] += result["pixels"]
            stats[worker]["time"] += result["time"]
            stats[worker]["batches"] += 1

            if next_index < len(images):

                batch = images[
                    next_index:next_index + args.batch_size
                ]

                comm.send(batch, dest=worker, tag=WORK)

                next_index += len(batch)

            else:

                comm.send(None, dest=worker, tag=STOP)
                active_workers -= 1

        records.sort(key=lambda record: record["filename"])

        with open(metadata_path, "w", newline="") as file:

            writer = csv.DictWriter(
                file,
                fieldnames=records[0].keys()
            )

            writer.writeheader()
            writer.writerows(records)

        elapsed = MPI.Wtime() - start

        valid = sum(record["valid"] for record in records)

        print("\n===== PROCESS STATISTICS =====")
        print("Rank 0: Manager")

        for worker, worker_stats in stats.items():

            print(
                f"Rank {worker}: "
                f"{worker_stats['images']} images, "
                f"{worker_stats['pixels']:,} pixels, "
                f"{worker_stats['batches']} batches, "
                f"{worker_stats['time']:.4f} s"
            )

        times = [
            worker_stats["time"]
            for worker_stats in stats.values()
        ]

        max_time = max(times)
        avg_time = sum(times) / len(times)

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

    # Worker processes
    else:

        while True:

            status = MPI.Status()

            batch = comm.recv(
                source=0,
                tag=MPI.ANY_TAG,
                status=status
            )

            if status.Get_tag() == STOP:
                break

            batch_start = time.perf_counter()

            local_records = []

            for path in batch:

                metadata = process_image(
                    path,
                    output_dir,
                    threads=args.threads
                )

                local_records.append(metadata)

            batch_elapsed = time.perf_counter() - batch_start

            result = {
                "records": local_records,
                "pixels": sum(
                    record["pixel_count"]
                    for record in local_records
                ),
                "time": batch_elapsed
            }

            comm.send(result, dest=0, tag=RESULT)


if __name__ == "__main__":
    main()
