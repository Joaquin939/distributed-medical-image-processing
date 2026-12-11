
import csv
import os
import re
import sys
import time
import random
import statistics
import subprocess
import argparse
from pathlib import Path

from validate import validate_implementation


ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "results" / "benchmarks"

RAW_CSV = OUTPUT_DIR / "raw_results.csv"
SUMMARY_CSV = OUTPUT_DIR / "summary_results.csv"
LOG_DIR = OUTPUT_DIR / "logs"

EXPECTED_IMAGES = 5856


def configuration(method, workers, threads, batch_size=0):

    processes = workers + 1 if method == "dynamic" else workers

    return {
        "method": method,
        "processes": processes,
        "workers": workers,
        "threads": threads,
        "batch_size": batch_size
    }


def get_configurations():

    configs = [
        configuration("sequential", 1, 1)
    ]

    # Experiment A: MPI scalability
    for workers in [2, 4, 6, 8]:

        configs.append(
            configuration("static", workers, 1)
        )

        configs.append(
            configuration("dynamic", workers, 1, 16)
        )

    # Experiment B: Hybrid MPI + OpenMP
    for workers, threads in [(2, 4), (4, 2)]:

        configs.append(
            configuration("static", workers, threads)
        )

        configs.append(
            configuration("dynamic", workers, threads, 16)
        )

    # Experiment C: Batch size analysis
    for batch_size in [1, 4, 8, 32, 64]:

        configs.append(
            configuration("dynamic", 4, 2, batch_size)
        )

    return configs


def configuration_name(config):

    return (
        f"{config['method']}"
        f"_p{config['processes']}"
        f"_w{config['workers']}"
        f"_t{config['threads']}"
        f"_b{config['batch_size']}"
    )


def build_command(config):

    if config["method"] == "sequential":

        return [
            sys.executable,
            "src/sequential.py"
        ]

    command = [
        "mpirun",
        "--bind-to", "none",
        "-np", str(config["processes"]),
        sys.executable,
        f"src/mpi_{config['method']}.py",
        "--threads", str(config["threads"])
    ]

    if config["method"] == "dynamic":

        command.extend([
            "--batch-size",
            str(config["batch_size"])
        ])

    return command


def extract_metric(output, label, required=True):

    pattern = rf"^{re.escape(label)}:\s*([0-9.]+)"

    match = re.search(
        pattern,
        output,
        re.MULTILINE
    )

    if match is None:

        if required:
            raise ValueError(f"Missing metric: {label}")

        return None

    return float(match.group(1))


def run_configuration(config, repetition):

    name = configuration_name(config)

    command = build_command(config)

    env = os.environ.copy()
    env["OMP_DYNAMIC"] = "FALSE"

    start = time.perf_counter()

    result = subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True
    )

    wall_time = time.perf_counter() - start

    output = result.stdout

    log_path = LOG_DIR / f"{name}_run{repetition}.txt"

    log_path.write_text(
        "COMMAND:\n"
        + " ".join(command)
        + "\n\nSTDOUT:\n"
        + output
        + "\n\nSTDERR:\n"
        + result.stderr
    )

    if result.returncode != 0:

        raise RuntimeError(
            f"Execution failed: {name}. See {log_path}"
        )

    execution_time = extract_metric(
        output, "Execution time"
    )

    processed = int(
        extract_metric(output, "Processed images")
    )

    valid = int(
        extract_metric(output, "Valid images")
    )

    invalid = int(
        extract_metric(output, "Invalid images")
    )

    load_balance = extract_metric(
        output,
        "Load balance",
        required=False
    )

    if execution_time <= 0:
        raise ValueError("Invalid execution time")

    if (
        processed != EXPECTED_IMAGES
        or valid != EXPECTED_IMAGES
        or invalid != 0
    ):

        raise RuntimeError(
            f"Image processing failed: {name}"
        )

    processing_threads = (
        config["workers"] * config["threads"]
    )

    total_resources = processing_threads

    if config["method"] == "dynamic":
        total_resources += 1

    return {
        **config,
        "configuration": name,
        "repetition": repetition,
        "processing_threads": processing_threads,
        "total_resources": total_resources,
        "processed_images": processed,
        "valid_images": valid,
        "invalid_images": invalid,
        "execution_time_s": execution_time,
        "wall_time_s": wall_time,
        "throughput": processed / execution_time,
        "load_balance": load_balance
    }


def append_result(record):

    exists = RAW_CSV.exists()

    with open(RAW_CSV, "a", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=record.keys()
        )

        if not exists:
            writer.writeheader()

        writer.writerow(record)


def generate_summary(records):

    baseline_times = [
        record["execution_time_s"]
        for record in records
        if record["method"] == "sequential"
    ]

    baseline_time = statistics.mean(baseline_times)

    grouped = {}

    for record in records:

        name = record["configuration"]

        grouped.setdefault(name, []).append(record)

    summary = []

    for name, runs in grouped.items():

        first = runs[0]

        times = [
            run["execution_time_s"]
            for run in runs
        ]

        balances = [
            run["load_balance"]
            for run in runs
            if run["load_balance"] is not None
        ]

        mean_time = statistics.mean(times)

        std_time = (
            statistics.stdev(times)
            if len(times) > 1 else 0.0
        )

        speedup = baseline_time / mean_time

        efficiency = (
            speedup / first["total_resources"] * 100
        )

        summary.append({
            "configuration": name,
            "method": first["method"],
            "processes": first["processes"],
            "workers": first["workers"],
            "threads": first["threads"],
            "batch_size": first["batch_size"],
            "processing_threads": first["processing_threads"],
            "total_resources": first["total_resources"],
            "repetitions": len(runs),
            "mean_time_s": mean_time,
            "std_time_s": std_time,
            "min_time_s": min(times),
            "max_time_s": max(times),
            "speedup": speedup,
            "efficiency_percent": efficiency,
            "throughput": EXPECTED_IMAGES / mean_time,
            "mean_load_balance": (
                statistics.mean(balances)
                if balances else None
            ),
            "valid_images": first["valid_images"],
            "invalid_images": first["invalid_images"]
        })

    summary.sort(
        key=lambda row: row["mean_time_s"]
    )

    with open(SUMMARY_CSV, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=summary[0].keys()
        )

        writer.writeheader()
        writer.writerows(summary)

    return summary


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--repetitions",
        type=int,
        default=3
    )

    parser.add_argument(
        "--quick",
        action="store_true"
    )

    args = parser.parse_args()

    if args.repetitions < 1:
        parser.error("--repetitions must be at least 1")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    configs = get_configurations()

    repetitions = args.repetitions

    if args.quick:

        configs = [
            configuration("sequential", 1, 1),
            configuration("static", 4, 1),
            configuration("dynamic", 4, 2, 16)
        ]

        repetitions = 1

    # Verify that the sequential baseline exists.
    baseline = ROOT / "results" / "sequential"

    if not (baseline / "metadata.csv").is_file():

        raise RuntimeError(
            "Sequential baseline not found. "
            "Run python src/sequential.py first."
        )

    if not (baseline / "images").is_dir():

        raise RuntimeError(
            "Sequential output images not found."
        )

    # Preserve previous benchmark results.
    if RAW_CSV.exists() or SUMMARY_CSV.exists():

        archive = OUTPUT_DIR / time.strftime(
            "archive_%Y%m%d_%H%M%S"
        )

        archive.mkdir(exist_ok=False)

        for path in [RAW_CSV, SUMMARY_CSV, LOG_DIR]:

            if path.exists():
                path.rename(archive / path.name)

        LOG_DIR.mkdir(exist_ok=True)

    total_runs = len(configs) * repetitions

    print("===== PERFORMANCE BENCHMARK =====")
    print(f"Configurations: {len(configs)}")
    print(f"Repetitions: {repetitions}")
    print(f"Total runs: {total_runs}")
    print(f"Images per run: {EXPECTED_IMAGES}")

    records = []
    completed = 0

    rng = random.Random(42)

    benchmark_start = time.perf_counter()

    for repetition in range(1, repetitions + 1):

        order = configs.copy()

        rng.shuffle(order)

        for config in order:

            completed += 1

            name = configuration_name(config)

            print(
                f"\n[{completed}/{total_runs}] "
                f"{name} | Run {repetition}",
                flush=True
            )

            record = run_configuration(
                config,
                repetition
            )

            print(
                f"Time: {record['execution_time_s']:.4f} s | "
                f"Throughput: {record['throughput']:.2f} img/s",
                flush=True
            )

            if record["load_balance"] is not None:

                print(
                    f"Load balance: "
                    f"{record['load_balance']:.2f}%"
                )

            print("Processing: PASSED", flush=True)

            # Validate the first repetition of each
            # parallel configuration.
            if repetition == 1 and config["method"] != "sequential":

                candidate = (
                    ROOT / "results" / f"mpi_{config['method']}"
                )

                print(
                    f"\nCorrectness validation: {name}",
                    flush=True
                )

                if not validate_implementation(
                    baseline,
                    candidate
                ):

                    raise RuntimeError(
                        f"Correctness validation failed: {name}"
                    )

                record["correctness_validation"] = "PASSED"

            else:

                record["correctness_validation"] = "NOT_RUN"

            records.append(record)

            append_result(record)

            # Brief pause between executions.
            time.sleep(3)

    summary = generate_summary(records)

    elapsed = time.perf_counter() - benchmark_start

    print("\n===== BENCHMARK COMPLETE =====")
    print(f"Completed runs: {len(records)}")
    print(f"Total time: {elapsed / 60:.2f} minutes")

    validated = sum(
        record["correctness_validation"] == "PASSED"
        for record in records
    )

    print(f"Correctness validations passed: {validated}")

    print("\n===== TOP 5 CONFIGURATIONS =====")

    for index, row in enumerate(summary[:5], start=1):

        print(
            f"{index}. {row['configuration']} | "
            f"Time: {row['mean_time_s']:.4f} s | "
            f"Speedup: {row['speedup']:.2f}x | "
            f"Efficiency: {row['efficiency_percent']:.2f}%"
        )

    print(f"\nRaw results: {RAW_CSV}")
    print(f"Summary results: {SUMMARY_CSV}")
    print(f"Execution logs: {LOG_DIR}")


if __name__ == "__main__":
    main()
