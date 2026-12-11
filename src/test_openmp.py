
import ctypes

from mpi4py import MPI
from processor import lib


lib.get_actual_threads.argtypes = [ctypes.c_int]
lib.get_actual_threads.restype = ctypes.c_int

comm = MPI.COMM_WORLD
rank = comm.Get_rank()

for requested in [1, 2, 4]:

    actual = lib.get_actual_threads(requested)

    status = "PASSED" if actual == requested else "FAILED"

    print(
        f"Rank {rank}: "
        f"Requested={requested}, "
        f"Actual={actual}, "
        f"{status}",
        flush=True
    )

    comm.Barrier()
