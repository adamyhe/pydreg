"""pydreg overlaps numba parallel=True kernels across Python threads (the
informative-position scan's two strands; scoring's feature prefetch against
numpy-backend predict). numba's workqueue threading layer, its fallback when
neither TBB nor libgomp is installed, aborts the process on concurrent
kernel launches, so _numba_guard.parallel_guard() serializes them there.
These tests force workqueue in a subprocess (the layer is fixed per process)
and check the overlapping code paths survive and give the same output as
this process's own layer."""

import os
import subprocess
import sys
import textwrap

import numba
import numpy as np

from pydreg import _numba_guard, features, infp
from pydreg.models import DREGModel


def _tiny_model(seed=4):
    # Same construction as test_backend's real-GPU test: a small random SVR
    # with DREGModel.predict's real code path.
    model = object.__new__(DREGModel)
    rng = np.random.default_rng(seed)
    model.n_features = 40
    model.n_sv = 3_001
    model.SV = rng.normal(size=(model.n_sv, model.n_features))
    model.coefs = rng.normal(size=model.n_sv)
    model.x_center = np.zeros(model.n_features)
    model.x_scale = np.ones(model.n_features)
    model.gamma = 0.01
    model.rho = 0.1
    model.y_scale = 1.0
    model.y_center = 0.0
    model._sq_sv = np.einsum("ij,ij->i", model.SV, model.SV)
    model._scorer_cache = {}
    return model


def _binned_inputs(seed=5):
    rng = np.random.default_rng(seed)
    raw = rng.poisson(0.5, size=400_000).astype(np.float64)
    csum = np.concatenate([[0.0], np.cumsum(raw)])
    window_sizes = np.array([10, 25, 50, 500, 5000], dtype=np.int64)
    half_n_windows = np.array([10, 10, 30, 20, 20], dtype=np.int64)
    max_dist = int(np.max(window_sizes * half_n_windows))
    offsets = rng.integers(max_dist, raw.size - max_dist, size=20_000)
    return csum, np.sort(offsets), window_sizes, half_n_windows


def _write_multi_chrom_pair(tmp_path):
    """Several chromosomes, each long enough that io.windowed_sum spans
    multiple 5 Mb read chunks, so the scan's two strand threads overlap many
    times."""
    from figwig import BigWigWriter

    rng = np.random.default_rng(0)
    sizes = {f"chr{i}": 12_000_000 + 1_000_003 * i for i in range(1, 4)}
    paths = []
    for strand, sign in (("plus", 1.0), ("minus", -1.0)):
        path = str(tmp_path / f"{strand}.bw")
        chroms, starts, values = [], [], []
        for chrom, size in sizes.items():
            pos = np.sort(rng.choice(size, size=size // 200, replace=False))
            chroms += [chrom] * pos.size
            starts += pos.tolist()
            values.append(sign * rng.integers(1, 5, size=pos.size))
        vals = np.concatenate(values).astype(np.float32)
        ends = [s + 1 for s in starts]
        with BigWigWriter(path, sizes) as bw:
            bw.write(chroms, starts, vals, ends=ends)
        paths.append(path)
    return paths


_CHILD = textwrap.dedent(
    """
    import sys, threading
    import numba, numpy as np
    from figwig import BigWigReader
    sys.path.insert(0, sys.argv[1])
    import test_numba_guard as t
    from pydreg import _numba_guard, features, infp

    guard = _numba_guard.parallel_guard()
    assert numba.threading_layer() == "workqueue", numba.threading_layer()
    assert guard is _numba_guard._KERNEL_LOCK

    # 1. The informative-position scan (minus strand on a worker thread).
    pos = infp.get_informative_positions(
        BigWigReader(sys.argv[2]), BigWigReader(sys.argv[3])
    )

    # 2. Scoring's overlap: feature binning on a worker thread while the
    #    main thread runs numpy-backend predict, started together, repeated.
    model, X = t._tiny_model(), np.random.default_rng(6).normal(size=(2_000, 40))
    args = t._binned_inputs()
    start = threading.Barrier(2)
    binned = []

    def worker():
        start.wait()
        for _ in range(20):
            binned.append(features._binned_sums_batch(*args))

    th = threading.Thread(target=worker)
    th.start()
    start.wait()
    scores = [model.predict(X, chunk=500) for _ in range(20)]
    th.join()

    np.savez(
        sys.argv[4], starts=pos["start"].to_numpy(), chroms=pos["chrom"].to_numpy(),
        binned=binned[-1], scores=scores[-1],
        binned_all_equal=all(np.array_equal(b, binned[0]) for b in binned),
        scores_all_equal=all(np.array_equal(s, scores[0]) for s in scores),
    )
    """
)


def test_overlapping_kernels_survive_workqueue_layer(tmp_path):
    plus, minus = _write_multi_chrom_pair(tmp_path)
    out = tmp_path / "child.npz"
    env = dict(os.environ, NUMBA_THREADING_LAYER="workqueue", NUMBA_NUM_THREADS="4")
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD, os.path.dirname(__file__), plus, minus, str(out)],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]

    # Same results as this process's own threading layer.
    from figwig import BigWigReader

    child = np.load(out, allow_pickle=True)
    assert child["binned_all_equal"] and child["scores_all_equal"]
    pos = infp.get_informative_positions(BigWigReader(plus), BigWigReader(minus))
    np.testing.assert_array_equal(child["starts"], pos["start"].to_numpy())
    np.testing.assert_array_equal(child["chroms"], pos["chrom"].to_numpy())
    np.testing.assert_array_equal(child["binned"], features._binned_sums_batch(*_binned_inputs()))
    X = np.random.default_rng(6).normal(size=(2_000, 40))
    np.testing.assert_array_equal(child["scores"], _tiny_model().predict(X, chunk=500))


def test_guard_is_a_no_op_outside_workqueue():
    guard = _numba_guard.parallel_guard()
    if numba.threading_layer() == "workqueue":
        assert guard is _numba_guard._KERNEL_LOCK
    else:
        assert guard is not _numba_guard._KERNEL_LOCK
        with guard:  # usable and re-enterable, never blocks
            with guard:
                pass
    assert _numba_guard.parallel_guard() is guard  # cached

