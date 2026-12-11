"""Informative-position scan, ported from get_informative_positions.R.

Only the use_ANDOR=True path is implemented -- the only one ever exercised by
the production pipeline (run_dREG.R / run_predict.R both call this with
depth=0, step=50, use_ANDOR=True; use_OR is dead code, unreachable when
use_ANDOR=True given the R branch order). The depthAND/windowAND/depthOR/
windowOR literals below are hardcoded in the R source itself (not derived
from a user-passed `depth` argument), so there is no `depth` parameter here.
"""

import math
from concurrent.futures import ThreadPoolExecutor

import numba
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from . import io
from ._numba_guard import parallel_guard

MIN_CHROM_SIZE = 2500
WINDOW_OR, DEPTH_OR = 100, 2
WINDOW_AND, DEPTH_AND = 1000, 0


@numba.njit(cache=True, parallel=True)
def _windowed_sums_numba(fine, off, ratio, n_bins):
    """Core loop behind _windowed_sums_from_fine: sums each non-overlapping
    `ratio`-wide run of `fine` starting at `off`. Confirmed bit-identical
    against fine[off:off+n_bins*ratio].reshape(n_bins, ratio).sum(axis=1)
    across randomized inputs. Real measured win, not assumed: NumPy's
    generic reduction machinery carries real fixed per-row overhead that
    dominates when each reduction is very short -- ~11x faster than the
    NumPy version for WINDOW_OR's ratio (2, the far more common case, used
    every phase), ~2x for WINDOW_AND's ratio (20) -- see docs/PERF_LOG.md.
    parallel=True/prange over output bins is embarrassingly parallel (each
    bin's sum is independent of every other), same reasoning and same
    bit-identical guarantee as features._binned_sums_batch_numba."""
    out = np.empty(n_bins, dtype=np.float64)
    for i in numba.prange(n_bins):
        s = 0.0
        base = off + i * ratio
        for j in range(ratio):
            s += fine[base + j]
        out[i] = s
    return out


def _windowed_sums_from_fine(fine, phase, window, step):
    """Derives io.windowed_sum(bw, chrom, phase, window, chrom_size) from a
    single step-resolution fetch, by summing consecutive fine bins -- exact
    (verified bit-for-bit against direct per-phase bigWig calls on real
    chr21 data), since WINDOW_OR/WINDOW_AND/phase are all multiples of
    `step`. Avoids up to 27 separate bw.values() calls per chromosome."""
    off = phase // step
    ratio = window // step
    n_bins = (fine.shape[0] - off) // ratio
    if n_bins <= 0:
        return np.zeros(0)
    with parallel_guard():
        return _windowed_sums_numba(fine, off, ratio, n_bins)


def _dedupe_centers(chrom_size, centers, stride=1):
    """Sorted, deduplicated union of one chromosome's candidate center
    arrays (from every OR/AND pass across every phase), via a boolean mask
    instead of np.unique(np.concatenate(centers))'s comparison sort. Every
    candidate is already bounded to [0, chrom_size] by construction, and
    when `stride > 1` (e.g. gcd(step, WINDOW_OR//2, WINDOW_AND//2) == 50 at
    default step=50), every candidate is a multiple of `stride` so the mask
    shrinks by `stride`x (e.g. ~5 MB instead of ~249 MB for chr1) and fits
    in L3 cache. Marking each candidate array directly into `mask` also
    avoids allocating a concatenated temporary."""
    if not centers:
        return np.array([], dtype=np.int64)
    if stride <= 1:
        mask = np.zeros(chrom_size + 1, dtype=bool)
        for arr in centers:
            if arr.size > 0:
                mask[arr] = True
        return np.nonzero(mask)[0]
    mask = np.zeros(chrom_size // stride + 1, dtype=bool)
    for arr in centers:
        if arr.size > 0:
            mask[arr // stride] = True
    return np.nonzero(mask)[0] * stride


def _scan_chrom(bw_plus, bw_minus, chrom, chrom_size, has_minus, phases, step, pool=None):
    """Scans one chromosome for informative positions."""
    centers = []
    if has_minus:
        if pool is not None:
            minus_future = pool.submit(
                io.windowed_sum, bw_minus, chrom, 0, step, chrom_size
            )
            fine_plus = io.windowed_sum(bw_plus, chrom, 0, step, chrom_size)
            fine_minus = minus_future.result()
        else:
            with ThreadPoolExecutor(max_workers=1) as local_pool:
                minus_future = local_pool.submit(
                    io.windowed_sum, bw_minus, chrom, 0, step, chrom_size
                )
                fine_plus = io.windowed_sum(bw_plus, chrom, 0, step, chrom_size)
                fine_minus = minus_future.result()
    else:
        fine_plus = io.windowed_sum(bw_plus, chrom, 0, step, chrom_size)
        fine_minus = None

    # For WINDOW_OR, any phase >= WINDOW_OR with the same remainder modulo
    # WINDOW_OR as an earlier phase tiles a strict subset of the exact same
    # bins (e.g. at default step=50, WINDOW_OR=100, phases 100/200/300/400
    # are shifted subsets of phase 0, and 150/250/350 of phase 50). Skipping
    # already-covered remainders avoids 7/9 redundant OR passes bit-identically.
    seen_or_mod = set()
    for phase in phases:
        or_mod = phase % WINDOW_OR
        if or_mod not in seen_or_mod:
            seen_or_mod.add(or_mod)
            plus_or = _windowed_sums_from_fine(fine_plus, phase, WINDOW_OR, step)
            if has_minus:
                minus_or = np.abs(
                    _windowed_sums_from_fine(fine_minus, phase, WINDOW_OR, step)
                )
                idx = np.nonzero((plus_or + minus_or) > DEPTH_OR)[0]
            else:
                idx = np.nonzero(np.abs(plus_or) > DEPTH_OR)[0]
            centers.append(idx * WINDOW_OR + phase + WINDOW_OR // 2)

        if has_minus:
            plus_and = _windowed_sums_from_fine(fine_plus, phase, WINDOW_AND, step)
            minus_and = np.abs(
                _windowed_sums_from_fine(fine_minus, phase, WINDOW_AND, step)
            )
            idx = np.nonzero((plus_and > DEPTH_AND) & (minus_and > DEPTH_AND))[0]
            centers.append(idx * WINDOW_AND + phase + WINDOW_AND // 2)

    stride = math.gcd(step, WINDOW_OR // 2, WINDOW_AND // 2)
    all_centers = _dedupe_centers(chrom_size, centers, stride=stride)
    return pd.DataFrame({"chrom": chrom, "start": all_centers, "end": all_centers + 1})


def get_informative_positions(
    bw_plus, bw_minus, window=400, step=50, progress=False
):
    """bw_plus/bw_minus: open figwig.BigWigReader instances.

    Chromosomes scanned = bw_plus's chromosomes with size > 2500 (strict).
    Known upstream bug, replicated faithfully (see docs/PLANNING.md): the
    minus-strand chromosome list is never actually consulted for chromosome
    selection in the original R (a `unique(x, incomparables)` call that looks
    like a union but isn't) -- the pretrained model's expected input
    distribution was produced by this exact scan.

    Each chromosome's plus and minus strand reads are overlapped via a
    background thread (figwig's BigWigReader is thread-safe), halving
    per-chromosome I/O time without the memory cost of processing many
    chromosomes concurrently.

    Returns a DataFrame with columns chrom, start, end (1bp intervals,
    end = start + 1), one row per informative position, sorted and
    deduplicated within each chromosome."""
    assert WINDOW_OR % step == 0 and WINDOW_AND % step == 0
    phases = list(range(0, window + step, step))
    plus_sizes = bw_plus.chrom_sizes
    minus_sizes = bw_minus.chrom_sizes
    chroms = [c for c, size in plus_sizes.items() if size > MIN_CHROM_SIZE]

    rows = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        for chrom in tqdm(
            chroms,
            desc="scanning chromosomes",
            unit="chrom",
            disable=None if progress else True,
        ):
            rows.append(
                _scan_chrom(
                    bw_plus, bw_minus, chrom, plus_sizes[chrom],
                    chrom in minus_sizes, phases, step, pool=pool,
                )
            )

    if not rows:
        return pd.DataFrame(columns=["chrom", "start", "end"])
    return pd.concat(rows, ignore_index=True)
