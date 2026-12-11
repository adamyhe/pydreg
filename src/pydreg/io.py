"""bigWig read helpers (operating on an already-open figwig.BigWigReader)
plus BED/tabix/bigWig output writers. Opening a reader is a direct
`figwig.BigWigReader(path)` call at its one real call site (pipeline.run) --
not wrapped here, since a bare pass-through added no behavior over calling
figwig directly. pydreg.infp and pydreg.features never open file handles
themselves either way; they only ever receive already-open readers.
"""

import logging

import numba
import numpy as np
from figwig import BigWigWriter

from ._numba_guard import parallel_guard
from ._tabix import write_bgzf_bed_and_tabix

logger = logging.getLogger(__name__)

_N_JOBS = 1


def set_reader_threads(n):
    """Sets the thread count for figwig's internal block decompression,
    used by windowed_sum and fetch_raw. Called once from pipeline.run
    so that figwig's I/O parallelism honors the same --cores value as
    every other parallel stage."""
    global _N_JOBS
    _N_JOBS = n


_WINDOWED_SUM_CHUNK_BP = 5_000_000


@numba.njit(cache=True, parallel=True)
def _sum_tiles_numba(raw, window, out, out_offset):
    """Sums each non-overlapping `window`-bp tile of `raw` (typically float32
    from figwig) directly into float64 `out[out_offset:]` in one parallel
    pass, avoiding a 40 MB float64 cast copy per 5M-bp chunk."""
    n_bins = raw.shape[0] // window
    for i in numba.prange(n_bins):
        s = 0.0
        base = i * window
        for j in range(window):
            s += np.float64(raw[base + j])
        out[out_offset + i] = s


def windowed_sum(bw, chrom, phase, window, chrom_size):
    """Exact literal sum of bw's signal in non-overlapping `window`-bp tiles
    starting at `phase`, tiling `[phase, phase + n_bins*window)`. Any trailing
    partial tile (narrower than `window`) at the chromosome end is dropped,
    matching get_informative_positions.R's assumed behavior (see
    docs/PLANNING.md). Returns an empty array if no full tile fits.

    Reads in chunks to bound transient memory: figwig returns raw
    base-resolution float32 values (no server-side binning like pybigtools
    had), and _sum_tiles_numba widens and reduces directly into the float64
    output buffer in one parallel pass without an intermediate float64 cast,
    capping transient memory at ~20 MB per call regardless of chromosome
    size."""
    n_bins = (chrom_size - phase) // window
    if n_bins <= 0:
        return np.zeros(0)

    chunk_bins = max(1, _WINDOWED_SUM_CHUNK_BP // window)
    result = np.empty(n_bins, dtype=np.float64)
    if n_bins <= chunk_bins:
        width = n_bins * window
        raw = bw.read([chrom], [phase], width=width, missing=0.0, n_jobs=_N_JOBS)
        with parallel_guard():
            _sum_tiles_numba(raw[0], window, result, 0)
        _check_finite_sums(result, chrom)
        return result

    offset = phase
    pos = 0
    remaining = n_bins
    while remaining > 0:
        this_bins = min(remaining, chunk_bins)
        this_width = this_bins * window
        raw = bw.read([chrom], [offset], width=this_width, missing=0.0, n_jobs=_N_JOBS)
        with parallel_guard():
            _sum_tiles_numba(raw[0], window, result, pos)
        pos += this_bins
        offset += this_width
        remaining -= this_bins
    _check_finite_sums(result, chrom)
    return result


def _check_finite_sums(sums, chrom):
    """Raises ValueError if windowed_sum's tile sums hold a non-finite value.
    Its reads never extend past the chromosome and `missing=0.0` zeroes
    uncovered bases and stored NaNs, so the only way a sum can be
    non-finite is an infinite value in the bigWig itself. Checking the sums
    (one per `window` bp) rather than the raw per-bp read keeps this cheap."""
    if not np.isfinite(sums).all():
        raise ValueError(
            f"bigWig holds an infinite value on {chrom}; dREG input must be "
            f"finite read counts."
        )


def fetch_raw(bw, chrom, start, end, dtype=np.float64):
    """Raw per-bp signal over [start, end), zero-filled at uncovered
    positions AND at any portion of the range outside the chromosome
    (start < 0 or end > chrom size). If the bigWig lacks `chrom` entirely,
    that strand contributes all-zero signal over the requested span. Always
    returns an array of length end - start, of `dtype`. figwig reads
    float32, so dtype=np.float32 skips a full-size cast copy -- what
    features._extract_features_cluster asks for, since its _abs_cumsum
    widens each value to float64 itself.

    The read itself is clamped to the chromosome and the overhang
    zero-padded here, rather than reading past the end and NaN-cleaning:
    figwig returns NaN only past a chromosome's end (`missing=0.0` already
    zeroes uncovered bases and stored NaNs), so the clamp makes the output
    NaN-free without an np.nan_to_num pass over every base -- which cost
    more than the read itself (see docs/PERF_LOG.md's 2026-11-01 entries).
    Infinite values are passed through; callers check for them (see
    features._check_finite)."""
    length = end - start
    if length <= 0:
        return np.zeros(0, dtype=dtype)
    if chrom not in bw.chrom_sizes:
        return np.zeros(length, dtype=dtype)
    read_start = max(0, start)
    read_end = min(end, bw.chrom_sizes[chrom])
    if read_end <= read_start:
        return np.zeros(length, dtype=dtype)
    raw = bw.read([chrom], [read_start], width=read_end - read_start,
                  missing=0.0, n_jobs=_N_JOBS)
    vals = raw[0].astype(dtype, copy=False)
    if read_start == start and read_end == end:
        return vals
    result = np.zeros(length, dtype=dtype)
    result[read_start - start:read_end - start] = vals
    return result


_CHECK_MIN_CHROM_BP = 100_000
_CHECK_WINDOW_BP = 1_000_000


def check_bigwig(bw, seed=0):
    """Port of dREG's check_bigwig (R/bigwig_check.R), which run_dREG.R
    runs on both strands before doing anything else and stops on failure.
    Samples one window of up to 1 Mb at a random spot on every chromosome
    longer than 100 kb and checks that its values are:

    - integers (a non-integer value means the file was likely normalized),
    - all one sign (a mix means the strands were likely merged),
    - mostly single-base runs: of the runs of consecutive bases equal to 1
      (or -1, if there are no 1s), more than 80% on average must be a
      single base, or the reads were likely mapped as whole regions rather
      than as 3' points. A chromosome only contributes if it has at least
      100 runs, and the check applies only when at least two do.

    Returns the list of failed checks as messages (empty if the file
    passes). Like R, it never raises; the caller decides.

    R draws the window's start unseeded (runif). Here it's seeded, so the
    same file always gets the same verdict. The run-counting reproduces one
    quirk of R's loop: it records a spurious single-base entry for the
    first index and never records the final run, so the counted runs are
    one fake point plus every real run but the last."""
    rng = np.random.default_rng(seed)
    is_integer = is_one_signed = True
    point_fractions = []
    for chrom, size in bw.chrom_sizes.items():
        if size <= _CHECK_MIN_CHROM_BP:
            continue
        start = int(rng.integers(0, size - _CHECK_MIN_CHROM_BP))
        width = min(_CHECK_WINDOW_BP, size - start)
        vals = bw.read([chrom], [start], width=width, missing=0.0, n_jobs=_N_JOBS)[0]

        is_integer &= bool(np.all(np.round(vals) == vals))
        is_one_signed &= bool(np.all(vals >= 0) or np.all(vals <= 0))

        idx = np.flatnonzero(vals == 1)
        if idx.size == 0:
            idx = np.flatnonzero(vals == -1)
        if idx.size == 0:
            continue
        breaks = np.flatnonzero(np.diff(idx) != 1)
        run_starts = idx[np.concatenate([[0], breaks + 1])]
        run_ends = idx[np.concatenate([breaks, [idx.size - 1]])]
        lengths = np.concatenate([[0], (run_ends - run_starts)[:-1]])
        if lengths.size >= 100:
            point_fractions.append(np.mean(lengths == 0))

    failures = []
    if not is_integer:
        failures.append("holds non-integer values; it might be normalized")
    if not is_one_signed:
        failures.append("mixes positive and negative values")
    if len(point_fractions) > 1 and np.mean(point_fractions) <= 0.8:
        failures.append(
            "looks like reads were mapped to regions, not single 3' positions"
        )
    return failures


def restrict_to_chrom_bounds(df, sizes, clip=False, label="intervals"):
    """Returns `df` (first three columns chrom, start, end) restricted to
    `[0, sizes[chrom]]`, logging a warning with the count of rows changed.

    clip=False drops every row that isn't fully inside its chromosome --
    for single-position tracks (informative/gap-filled positions), where
    a clipped point would no longer sit on its grid and could collide
    with another point at the edge. clip=True instead truncates intervals
    to the chromosome and drops only those left empty -- for peaks, where
    a real peak touching the edge should survive. Rows on chromosomes
    absent from `sizes` are dropped either way.

    Exists because peaks.find_gap_infp reproduces R's score-scaled gap
    filling, which can place points up to ~800bp past a chromosome's end
    or below 0 (GitHub issue #40; dREG's own R has the same behavior and
    its bedGraphToBigWig call fails silently). Those positions are kept
    in pydreg's in-memory results for parity with R; only the written
    files are restricted, since BED/bigWig intervals outside a chromosome
    are invalid (figwig rejects them outright). Returns `df` itself,
    unchanged and uncopied, when every row is already in bounds."""
    if df is None or len(df) == 0:
        return df
    chrom_col, start_col, end_col = df.columns[0], df.columns[1], df.columns[2]
    size = df[chrom_col].map(sizes)
    known = size.notna().to_numpy()
    size = size.fillna(0).to_numpy()
    starts = df[start_col].to_numpy()
    ends = df[end_col].to_numpy()

    if not clip:
        keep = known & (starts >= 0) & (ends <= size)
        n_bad = int((~keep).sum())
        if n_bad == 0:
            return df
        logger.warning(
            "dropping %d of %d %s outside their chromosome's bounds",
            n_bad, len(df), label,
        )
        return df[keep]

    new_starts = np.maximum(starts, 0).astype(starts.dtype, copy=False)
    new_ends = np.minimum(ends, size).astype(ends.dtype, copy=False)
    keep = known & (new_ends > new_starts)
    changed = keep & ((new_starts != starts) | (new_ends != ends))
    n_dropped = int((~keep).sum())
    n_clipped = int(changed.sum())
    if n_dropped == 0 and n_clipped == 0:
        return df
    logger.warning(
        "clipping %d and dropping %d of %d %s extending outside their "
        "chromosome's bounds",
        n_clipped, n_dropped, len(df), label,
    )
    df = df.copy()
    df[start_col] = new_starts
    df[end_col] = new_ends
    return df[keep]


def write_bed_gz(df, path, columns=None):
    """Sorts `df` by (chrom, start) and writes it as a bgzipped, tabix-indexed
    BED file at `path` (which should end in .bed.gz), along with `path + '.tbi'`.
    `columns` selects and orders the columns to write (defaults to all of df's
    columns); the first three must be chrom, start, end. Returns the .bed.gz
    path."""
    if columns is not None:
        df = df[columns]
    chrom_col, start_col, end_col = df.columns[0], df.columns[1], df.columns[2]
    df = df.copy()
    # Genomic coordinates must be integers; upstream arithmetic (e.g. in
    # pydreg.rfsplit) can leave them as whole-numbered floats, which looks
    # sloppy in text output and breaks write_bigwig's strict int contract
    # below -- enforce int here, once, for every writer.
    df[start_col] = df[start_col].astype(int)
    df[end_col] = df[end_col].astype(int)
    if not _is_sorted_bed(df, chrom_col, start_col):
        df = df.sort_values([chrom_col, start_col], kind="stable")

    assert path.endswith(".bed.gz")
    return write_bgzf_bed_and_tabix(df, path)


def _is_sorted_bed(df, chrom_col, start_col):
    n = len(df)
    if n <= 1:
        return True
    chroms = df[chrom_col].to_numpy()
    starts = df[start_col].to_numpy()
    same_chrom = chroms[1:] == chroms[:-1]
    if not np.all(starts[1:][same_chrom] >= starts[:-1][same_chrom]):
        return False
    diff_idx = np.flatnonzero(~same_chrom)
    if diff_idx.size == 0:
        return True
    try:
        return bool(np.all(chroms[diff_idx] < chroms[diff_idx + 1]))
    except TypeError:
        return False


def write_bigwig(path, sizes, df, value_col=None, n_jobs=None):
    """Writes `df` (columns chrom, start, end, [value]) as a bigWig track at
    `path`. `value_col` names the value column if df has more than 3 columns
    (defaults to the 4th column). Input is sorted by (chrom, start) first if
    not already sorted -- bigWig requires non-overlapping, sorted intervals."""
    chrom_col, start_col, end_col = df.columns[0], df.columns[1], df.columns[2]
    if value_col is None:
        value_col = df.columns[3]
    if not _is_sorted_bed(df, chrom_col, start_col):
        df = df.sort_values([chrom_col, start_col], kind="stable")

    writer_jobs = _N_JOBS if n_jobs is None else n_jobs
    with BigWigWriter(path, sizes, n_jobs=writer_jobs) as bw:
        bw.write(
            df[chrom_col].to_numpy(),
            df[start_col].to_numpy().astype(int, copy=False),
            df[value_col].to_numpy().astype(float, copy=False),
            ends=df[end_col].to_numpy().astype(int, copy=False),
        )
