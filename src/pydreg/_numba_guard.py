"""Keeps pydreg's numba parallel=True kernels from running concurrently under
numba's workqueue threading layer.

pydreg overlaps work across Python threads in two places: the informative-
position scan reads and sums the minus strand on a worker thread while the
main thread does the plus strand (infp._scan_chrom -> io.windowed_sum), and
SVR scoring prefetches the next chunk's features on a worker thread while
the main thread scores the current one (pipeline._score_positions; on the
numpy backend both sides run parallel kernels). numba's TBB and OpenMP
threading layers accept parallel kernels launched from several threads at
once, but its workqueue layer, the fallback when neither TBB (2021.6+) nor
libgomp is available (slim/distroless containers, and possibly macOS
without libomp), aborts the whole process with "Concurrent access has been
detected".

parallel_guard() returns a shared lock under workqueue and a no-op context
manager otherwise, so TBB/OpenMP systems run exactly as before, and
workqueue systems serialize only the kernel calls themselves (the bigWig
reads and other work around them still overlap). Every caller of a
parallel=True kernel in pydreg goes through it. The kernels' results don't
depend on scheduling, so output is identical either way.
"""

import contextlib
import threading

import numba

_KERNEL_LOCK = threading.Lock()
_INIT_LOCK = threading.Lock()
_guard = None


def parallel_guard():
    """Context manager to wrap every call of a parallel=True numba kernel in.
    The threading layer is fixed once numba launches its thread pool, so it
    is looked up once (launching the pool if nothing has yet) and cached."""
    global _guard
    guard = _guard
    if guard is None:
        with _INIT_LOCK:
            if _guard is None:
                numba.get_num_threads()  # launches the pool, fixing the layer
                if numba.threading_layer() == "workqueue":
                    _guard = _KERNEL_LOCK
                else:
                    _guard = contextlib.nullcontext()
            guard = _guard
    return guard
