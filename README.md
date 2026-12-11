# Distributed Medical Image Processing

**CIIC 5019 – High-Performance Computing**  
**Author:** Joaquín Arraiza Morales

## Overview

Medical image preprocessing pipeline using MPI and OpenMP. The project processes 5,856 chest X-ray images and evaluates sequential, static, dynamic, and hybrid parallel computing strategies.

## Requirements

- Python 3.15
- GCC 16 with OpenMP
- Open MPI 5.0.11

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
gcc-16 -O3 -fopenmp -shared -fPIC src/kernels.c -o src/libkernels.dylib
export OMP_DYNAMIC=FALSE
```

## Dataset

Download the dataset from:

https://data.mendeley.com/datasets/rscbjbr9sj/2

Extract the `chest_xray` folder into `data/`.

## Execution

Sequential:

```bash
python src/sequential.py
```

MPI Static:

```bash
mpirun --bind-to none -np 4 python src/mpi_static.py --threads 1
```

MPI Dynamic:

```bash
mpirun --bind-to none -np 5 python src/mpi_dynamic.py --threads 1 --batch-size 16
```

Hybrid MPI + OpenMP:

```bash
mpirun --bind-to none -np 5 python src/mpi_dynamic.py --threads 2 --batch-size 16
```

## Validation and Benchmarks

After executing the sequential, static, and dynamic implementations:

```bash
python src/test_kernels.py
python src/validate.py
python src/benchmark.py --repetitions 3
python src/plot_results.py
```

Benchmark results and figures are saved in `results/`.

## Results

- 54 successful benchmark executions.
- 17 successful correctness validations.
- Maximum speedup: 4.26×.
- Execution time reduction: 76.52%.
- Maximum pixel difference in validated outputs: 0.

All experiments were conducted on a single macOS ARM64 computer.