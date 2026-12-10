"""BED-DataFrame-shaped peak-calling operations, ported from peak_calling.R.
Depends only on pydreg.stats and pydreg.rfsplit -- never on pydreg.io/
features/models/backend directly. The two steps that need to re-score newly
generated candidate positions (get_dense_infp's gap-filling and
densification) take a `score_fn(bed_df, desc="scoring") -> np.ndarray`
callback instead of importing a scoring backend themselves; pydreg.pipeline
supplies the real one (wiring together bigwig readers, feature extraction,
and the chosen DREGModel backend). `desc` is only used to label that call's
progress bar -- passed through per-callsite below so the gap-fill and
10bp-redensification passes show up distinctly instead of both saying the
generic "scoring".

Several upstream R bugs are replicated faithfully here, not fixed -- the
pretrained pipeline's expected behavior was produced by this exact code
(see docs/PLANNING.md for the full list and reasoning):

- merge_broad_peak: the separation-index sentinel is only ever prepended
  (0), never appended, so the LAST contiguous group of rows per chromosome
  (after the final big gap, or the whole chromosome if no gap >= `join`
  exists at all) is always silently dropped -- never becomes a broad peak.
  Groups of exactly one row are also filtered out.
- find_gap_infp: relies on R's `a:b` colon operator, which counts DOWN and
  never returns empty when a > b (e.g. `1:0` is `[1, 0]`, not `[]`) -- see
  `_r_colon` below.
"""

import logging
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import threadpoolctl
from scipy.stats import false_discovery_control
from tqdm.auto import tqdm

from . import rfsplit, stats

PEAK_CALLING_BLOCK_WIDTH = 500
_WORKER_STATE = {}
logger = logging.getLogger(__name__)


def _is_sorted_by_chrom_start(df, chrom_col, start_col):
    """Fast O(N) check whether `df` is already sorted lexicographically by
    (chrom_col, start_col) with contiguous chromosome blocks."""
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


def _ensure_sorted_by_chrom_start(df, chrom_col, start_col):
    """Returns `df` sorted by `[chrom_col, start_col]` (stable), avoiding a
    multi-million-row copy and sort when it is already sorted."""
    if _is_sorted_by_chrom_start(df, chrom_col, start_col):
        return df
    return df.sort_values([chrom_col, start_col], kind="stable")


def _chrom_slices(df, chrom_col):
    """Maps each chromosome to its contiguous `(lo, hi)` row slice in a
    DataFrame already sorted/grouped by `chrom_col` -- one O(N) pass instead
    of an O(n_chroms * N) repeated `df[df[chrom_col] == chrom]` scan."""
    n = len(df)
    if n == 0:
        return {}
    chroms = df[chrom_col].to_numpy()
    edges = np.flatnonzero(chroms[1:] != chroms[:-1]) + 1
    starts = np.concatenate(([0], edges))
    ends = np.concatenate((edges, [n]))
    return {chroms[s]: (int(s), int(e)) for s, e in zip(starts, ends)}


def _r_colon(a, b):
    """R's `a:b`: ascending if a<=b, descending if a>b -- never empty."""
    if a <= b:
        return np.arange(a, b + 1)
    return np.arange(a, b - 1, -1)


def merge_broad_peak(pred_bed, threshold, join=500):
    """pred_bed: DataFrame with columns chrom, start, end, score (any
    names, first 4 columns used positionally, matching the R original's
    column-index access)."""
    chrom_col, start_col, end_col, score_col = pred_bed.columns[:4]
    pred_bed = pred_bed[pred_bed[score_col] >= threshold].copy()
    if len(pred_bed) == 0:
        return None

    pred_bed[start_col] = pred_bed[start_col] - 50
    pred_bed[end_col] = pred_bed[end_col] + 50
    pred_bed = pred_bed.sort_values([chrom_col, start_col], kind="stable")

    peak_rows = []
    for chrom, chr_rows in pred_bed.groupby(chrom_col, sort=False):
        starts = chr_rows[start_col].to_numpy()
        ends = chr_rows[end_col].to_numpy()

        gap_after = np.nonzero(starts[1:] - ends[:-1] >= join)[0] + 1  # 1-indexed rows
        separe_idx = np.concatenate([[0], gap_after])

        group_start = separe_idx[:-1] + 1  # 1-indexed, inclusive
        group_end = separe_idx[1:]
        keep = group_start != group_end
        group_start, group_end = group_start[keep], group_end[keep]

        for gs, ge in zip(group_start, group_end):
            peak_rows.append({"chrom": chrom, "start": starts[gs - 1], "end": ends[ge - 1]})

    if not peak_rows:
        return None
    return pd.DataFrame(peak_rows)


def get_broadpeak_summary(infp_bed, threshold=0):
    """min/max/mean/sum/std/count of informative-position scores within
    each merged broad-peak interval -- replaces the one bedmap call in the
    original R. Peaks are non-overlapping and both tables are sorted, so
    this is a per-chromosome searchsorted grouping, not a general interval
    join."""
    peak_bed = merge_broad_peak(infp_bed, threshold)
    if peak_bed is None or len(peak_bed) == 0:
        return None

    chrom_col, start_col, end_col, score_col = infp_bed.columns[:4]
    infp_sorted = _ensure_sorted_by_chrom_start(infp_bed, chrom_col, start_col)
    infp_starts_all = infp_sorted[start_col].to_numpy()
    infp_scores_all = infp_sorted[score_col].to_numpy()
    chrom_slices = _chrom_slices(infp_sorted, chrom_col)

    rows = []
    for chrom, chr_peaks in peak_bed.groupby("chrom", sort=False):
        c_lo, c_hi = chrom_slices.get(chrom, (0, 0))
        infp_starts = infp_starts_all[c_lo:c_hi]
        infp_scores = infp_scores_all[c_lo:c_hi]

        # Batch both searchsorted calls across all of this chromosome's
        # peaks at once (was 2 calls per peak); the per-peak reduction
        # itself stays a plain slice + scalar numpy call (unchanged
        # numerics) since window sizes are ragged.
        peak_starts = chr_peaks["start"].to_numpy()
        peak_ends = chr_peaks["end"].to_numpy()
        lo_arr = np.searchsorted(infp_starts, peak_starts, side="left")
        hi_arr = np.searchsorted(infp_starts, peak_ends, side="left")

        for start, end, lo, hi in zip(peak_starts, peak_ends, lo_arr, hi_arr):
            scores = infp_scores[lo:hi]
            rows.append(
                {
                    "chrom": chrom,
                    "start": start,
                    "end": end,
                    "min": scores.min(),
                    "max": scores.max(),
                    "mean": scores.mean(),
                    "sum": scores.sum(),
                    "stdev": scores.std(ddof=1) if scores.shape[0] > 1 else 0.0,
                    "count": scores.shape[0],
                }
            )
    return pd.DataFrame(rows)


def find_gap_infp(dreg_pred, threshold=0.2):
    """Fills 50bp-spaced candidate points into gaps (>50bp) between
    consecutive informative positions, near whichever side of the gap has a
    promising score, so downstream peak-splitting has a well-sampled
    profile through candidate regions. dreg_pred: DataFrame with columns
    chrom, start, end, score (first 4 columns used positionally)."""
    chrom_col, start_col, end_col, score_col = dreg_pred.columns[:4]
    dreg_pred = _ensure_sorted_by_chrom_start(dreg_pred, chrom_col, start_col)
    starts_all = dreg_pred[start_col].to_numpy()
    scores_all = dreg_pred[score_col].to_numpy()

    chunks = []
    for chrom, (c_lo, c_hi) in _chrom_slices(dreg_pred, chrom_col).items():
        starts = starts_all[c_lo:c_hi]
        scores = scores_all[c_lo:c_hi]
        if starts.shape[0] < 2:
            continue
        dist = starts[1:] - starts[:-1]
        active = np.nonzero(
            (dist > 50) & ((scores[:-1] > threshold) | (scores[1:] > threshold))
        )[0]
        if active.size == 0:
            continue

        positions = []
        for j in active:
            gap = dist[j]
            if scores[j] > threshold:
                r_maxpos = (
                    int((gap - 50) // 50)
                    if gap < 500
                    else int(math.ceil((scores[j] - threshold) / 0.05))
                )
                positions.append(starts[j] + _r_colon(1, r_maxpos) * 50)

            if scores[j + 1] > threshold:
                r_maxpos = (
                    int((gap - 50) // 50)
                    if gap < 500
                    else int(math.ceil((scores[j + 1] - threshold) / 0.05))
                )
                positions.append(starts[j + 1] - _r_colon(r_maxpos, 1) * 50)

        cand = np.unique(np.concatenate(positions))
        # Deduplicate against existing positions on this chromosome via
        # binary search on the already-sorted `starts` array (avoids building
        # a multi-million-tuple Python set and MultiIndex).
        idx = np.searchsorted(starts, cand)
        in_existing = (idx < starts.shape[0]) & (
            starts[np.minimum(idx, starts.shape[0] - 1)] == cand
        )
        cand = cand[~in_existing]
        if cand.size > 0:
            chunks.append(
                pd.DataFrame({"chrom": chrom, "start": cand, "end": cand + 1})
            )

    if not chunks:
        return None
    return pd.concat(chunks, ignore_index=True)


def get_dense_infp(infp_bed, score_fn, threshold=0.05):
    """Orchestrates the full densification pipeline: derives the Laplace
    noise-model significance floor `min_score`, fills and scores gap
    positions, merges into broad peaks, then re-densifies at 10bp
    resolution inside promising broad peaks and merges those in too.

    infp_bed: DataFrame with columns chrom, start, end, score (the
    already-scored informative positions). score_fn(bed_df, desc="scoring")
    -> np.ndarray: scores a chrom/start/end DataFrame at its given positions
    (supplied by pydreg.pipeline); desc only labels that call's progress bar.

    Returns (dense_infp, peak_broad, min_score); dense_infp has an
    additional `infp` column (1 = original informative position, 0 =
    gap-filled/densified)."""
    chrom_col, start_col, end_col, score_col = infp_bed.columns[:4]

    score_values = infp_bed[score_col].to_numpy()
    negative = score_values[score_values < 0]
    zeros = score_values[score_values == 0]
    noise = np.concatenate([negative, np.abs(negative), zeros])
    sigma = stats.get_laplace_sigma(noise)
    min_score = stats.get_laplace_quantile(sigma, 0.001)
    n_neg, n_zero, n_noise = len(negative), len(zeros), len(noise)
    finite_scores = score_values[np.isfinite(score_values)]
    if finite_scores.size:
        logger.info(
            "informative score distribution: min=%.4f q01=%.4f median=%.4f q99=%.4f max=%.4f; "
            "negative=%d zero=%d noise=%d sigma=%s",
            np.min(finite_scores),
            np.quantile(finite_scores, 0.01),
            np.median(finite_scores),
            np.quantile(finite_scores, 0.99),
            np.max(finite_scores),
            n_neg,
            n_zero,
            n_noise,
            f"{sigma:.6g}" if np.isfinite(sigma) else "nan",
        )
    else:
        logger.warning("informative scores contain no finite values")
    # Release multi-million-element temporary arrays before gap-fill/densify.
    del negative, zeros, noise, finite_scores, score_values

    if not np.isfinite(min_score):
        raise ValueError(
            "could not estimate finite min_score from negative/zero score tail "
            f"(negative={n_neg}, zero={n_zero}); this usually means "
            "the scoring backend or input/model convention is wrong"
        )

    gap_bed = find_gap_infp(
        infp_bed[[chrom_col, start_col, end_col, score_col]], min_score
    )
    if gap_bed is not None and len(gap_bed) > 0:
        gap_bed = gap_bed[["chrom", "start", "end"]]
        gap_bed.columns = [chrom_col, start_col, end_col]
        gap_bed[score_col] = score_fn(gap_bed, desc="scoring gap-filled positions")
        n_gap = len(gap_bed)
        # Concatenate directly without copying infp_bed first, then attach a
        # compact int8 infp flag (8x smaller than int64).
        newinfp = pd.concat([gap_bed, infp_bed], ignore_index=True)
        del gap_bed
        infp_bed = None
        infp_flag = np.empty(len(newinfp), dtype=np.int8)
        infp_flag[:n_gap] = 0
        infp_flag[n_gap:] = 1
        newinfp["infp"] = infp_flag
        del infp_flag
    else:
        newinfp = infp_bed.copy()
        infp_bed = None
        newinfp["infp"] = np.int8(1)
    newinfp = _ensure_sorted_by_chrom_start(newinfp, chrom_col, start_col).reset_index(
        drop=True
    )

    peak_broad = get_broadpeak_summary(
        newinfp[[chrom_col, start_col, end_col, score_col]], threshold=0.05
    )

    dense_infp = _pred_dense_infp(
        peak_broad[peak_broad["max"] >= min_score] if peak_broad is not None else None,
        newinfp,
        score_fn,
        chrom_col,
        start_col,
        end_col,
        score_col,
    )
    return dense_infp, peak_broad, min_score


def _pred_dense_infp(
    dreg_peak, newinfp, score_fn, chrom_col, start_col, end_col, score_col
):
    if dreg_peak is None or len(dreg_peak) == 0:
        return newinfp

    newinfp_sorted = _ensure_sorted_by_chrom_start(newinfp, chrom_col, start_col)
    starts_all = newinfp_sorted[start_col].to_numpy()
    chrom_slices = _chrom_slices(newinfp_sorted, chrom_col)

    new_dense = []
    for chrom, chr_peaks in dreg_peak.groupby("chrom", sort=False):
        c_lo, c_hi = chrom_slices.get(chrom, (0, 0))
        existing_starts = starts_all[c_lo:c_hi]

        # Build every peak's 10bp grid (+ explicit end points), deduplicating
        # once per chromosome and filtering against sorted `existing_starts`
        # via searchsorted instead of per-peak np.unique + np.isin.
        p_starts = chr_peaks["start"].to_numpy()
        p_ends = chr_peaks["end"].to_numpy()
        if p_starts.size == 0:
            continue
        all_pos = [np.arange(s, e, 10) for s, e in zip(p_starts, p_ends)]
        all_pos.append(p_ends)
        candidate = np.unique(np.concatenate(all_pos)).astype(int)
        if existing_starts.size > 0:
            idx = np.searchsorted(existing_starts, candidate)
            in_existing = (idx < existing_starts.shape[0]) & (
                existing_starts[np.minimum(idx, existing_starts.shape[0] - 1)]
                == candidate
            )
            positions = candidate[~in_existing]
        else:
            positions = candidate
        if positions.size > 0:
            new_dense.append(pd.DataFrame({chrom_col: chrom, start_col: positions}))

    if not new_dense:
        return newinfp

    r_dense = pd.concat(new_dense, ignore_index=True)
    r_dense[end_col] = r_dense[start_col] + 1
    r_dense[score_col] = score_fn(
        r_dense, desc="scoring 10bp-densified broad-peak positions"
    )
    r_dense = r_dense[r_dense[score_col] > 0.05]
    if len(r_dense) == 0:
        return newinfp

    r_dense["infp"] = np.int8(0)
    newinfp = pd.concat([newinfp, r_dense], ignore_index=True)
    del r_dense
    return newinfp.sort_values([chrom_col, start_col], kind="stable").reset_index(
        drop=True
    )


def _init_peak_worker(
    rf_model,
    min_score,
    smoothwidth,
    cor_mat,
    pmv_laplace_cdf_maxpts=25000,
    pmv_laplace_cdf_eps=1e-3,
    pmv_laplace_tail_tol=stats.PMV_LAPLACE_FAST_TAIL_TOL,
):
    # Each pmv_laplace call does a handful of tiny (order-5) Cholesky
    # decompositions inside SciPy's Genz-Bretz CDF integration -- far too
    # small to benefit from BLAS multithreading, but with `cores` worker
    # processes each independently defaulting to a full-machine-sized BLAS
    # thread pool, this oversubscribes real cores by a large factor (e.g.
    # 16 workers x 48-thread default on a 48-core box) for zero benefit.
    # Pin every worker (and the main process, for the cores<=1 serial
    # fallback -- this is called there too) to a single BLAS thread;
    # persists process-wide since this isn't used as a context manager
    # (see threadpoolctl.threadpool_limits's own docs).
    threadpoolctl.threadpool_limits(limits=1)
    _WORKER_STATE["rf_model"] = rf_model
    _WORKER_STATE["min_score"] = min_score
    _WORKER_STATE["smoothwidth"] = smoothwidth
    _WORKER_STATE["cor_mat"] = cor_mat
    stats.set_pmv_laplace_cdf_options(pmv_laplace_cdf_maxpts, pmv_laplace_cdf_eps)
    stats.set_pmv_laplace_tail_tol(pmv_laplace_tail_tol)


def _call_peak_block(task):
    chrom, peak_starts, peak_ends, infp_starts, infp_ends, infp_scores, seed_key = task
    # seed_key is None (unseeded) or (seed, block_index) -- see call_peaks's
    # `seed` parameter. Built here rather than passed as a SeedSequence so
    # the task payload stays plain ints; the key is what matters, and it's
    # derived from the block's index in `tasks`, never from the worker or
    # from completion order.
    seed_seq = (
        None
        if seed_key is None
        else np.random.SeedSequence(entropy=seed_key[0], spawn_key=(seed_key[1],))
    )
    rf_model = _WORKER_STATE["rf_model"]
    min_score = _WORKER_STATE["min_score"]
    smoothwidth = _WORKER_STATE["smoothwidth"]
    cor_mat = _WORKER_STATE["cor_mat"]

    t0 = time.perf_counter()
    pmv_before = stats.get_pmv_laplace_profile()
    find_rf_peaks_seconds = 0.0
    raw_rows = []
    for peak_start, peak_end in zip(peak_starts, peak_ends):
        lo = np.searchsorted(infp_starts, peak_start, side="left")
        hi = np.searchsorted(infp_ends, peak_end, side="right")
        xp, yp = infp_starts[lo:hi], infp_scores[lo:hi]
        if xp.shape[0] <= 3 or yp.max() <= min_score:
            continue

        t_find_rf_peaks = time.perf_counter()
        result = rfsplit.find_rf_peaks(
            rf_model,
            xp,
            yp,
            amp_threshold=min_score,
            smoothwidth=smoothwidth,
            cor_mat=cor_mat,
            seed_seq=seed_seq,
        )
        find_rf_peaks_seconds += time.perf_counter() - t_find_rf_peaks
        if result is None:
            continue
        result = result.copy()
        result.insert(0, "chr", chrom)
        raw_rows.append(result)

    pmv_after = stats.get_pmv_laplace_profile()
    profile = {
        "peaks": len(peak_starts),
        "seconds": time.perf_counter() - t0,
        "find_rf_peaks_seconds": find_rf_peaks_seconds,
        "pmv_calls": pmv_after["calls"] - pmv_before["calls"],
        "pmv_seconds": pmv_after["seconds"] - pmv_before["seconds"],
        "pmv_cdf_evals": pmv_after["cdf_evals"] - pmv_before["cdf_evals"],
    }
    if not raw_rows:
        return None, profile
    return pd.concat(raw_rows, ignore_index=True), profile


def _attach_seed_keys(tasks, seed):
    """Append each block's QMC seed key to its task tuple: None when
    unseeded, else (seed, block_index).

    The index comes from enumerating the fully-materialized, deterministic
    task list, so it names the same block no matter how many workers run or
    in what order they finish -- the property that makes a seeded run
    reproducible across `cores` values. See call_peaks's `seed` parameter."""
    if seed is None:
        return [task + (None,) for task in tasks]
    return [task + ((int(seed), idx),) for idx, task in enumerate(tasks)]


def _peak_calling_tasks(
    dense_sorted, candidates, chrom_col, start_col, end_col, block_width
):
    starts_all = dense_sorted[start_col].to_numpy()
    ends_all = dense_sorted[end_col].to_numpy()
    scores_all = dense_sorted.iloc[:, 3].to_numpy()
    chrom_slices = _chrom_slices(dense_sorted, chrom_col)

    for chrom, chr_peaks in candidates.groupby("chrom", sort=False):
        c_lo, c_hi = chrom_slices.get(chrom, (0, 0))
        infp_starts = starts_all[c_lo:c_hi]
        infp_ends = ends_all[c_lo:c_hi]
        infp_scores = scores_all[c_lo:c_hi]
        peak_starts_all = chr_peaks["start"].to_numpy()
        peak_ends_all = chr_peaks["end"].to_numpy()

        for start in range(0, len(chr_peaks), block_width):
            end = min(start + block_width, len(chr_peaks))
            block_starts = peak_starts_all[start:end]
            block_ends = peak_ends_all[start:end]

            # Mirror legacy dREG's block split: each worker gets only the
            # dense informative points spanning its 500 broad peaks.
            lo = np.searchsorted(infp_starts, block_starts[0], side="left")
            hi = np.searchsorted(infp_ends, block_ends[-1], side="right")
            yield (
                chrom,
                block_starts,
                block_ends,
                infp_starts[lo:hi],
                infp_ends[lo:hi],
                infp_scores[lo:hi],
            )


def call_peaks(
    dense_infp,
    peak_broad,
    min_score,
    rf_model,
    smoothwidth=4,
    pv_adjust="fdr",
    pv_threshold=0.05,
    progress=False,
    cores=1,
    peak_calling_block_width=100,
    pmv_laplace_cdf_maxpts=25000,
    pmv_laplace_cdf_eps=1e-3,
    pmv_laplace_tail_tol=stats.PMV_LAPLACE_FAST_TAIL_TOL,
    seed=None,
):
    """The find_rf_peaks-calling orchestration from peak_calling.R's
    start_calling(): one genome-wide cor_mat, then an independent call to
    rfsplit.find_rf_peaks() per broad peak whose max score clears
    min_score. When cores > 1, candidate broad peaks are split
    into blocks and processed in worker processes, matching legacy dREG's
    BLOCKWIDTH/snowfall execution model but allowing smaller blocks for
    better load balancing. `cores` is the same value pipeline.run() passes
    to numba.set_num_threads() for the feature-extraction/informative-
    position-scanning kernels -- one pipeline-wide core budget, not a
    peak-calling-specific one; this function just spends its share on
    processes rather than numba threads.

    dense_infp: DataFrame with columns chrom, start, end, score (+ infp
    flag, unused here). peak_broad: DataFrame from get_broadpeak_summary
    (columns chrom, start, end, min, max, mean, sum, stdev, count).

    progress: show a tqdm progress bar over candidate broad peaks
    (auto-hidden if stdout isn't a terminal).

    Returns (raw_peak, peak_bed): raw_peak has all candidate peaks
    pre-FDR-filter (columns chrom, start, end, score, prob, smooth_mode,
    original_mode, centroid); peak_bed is raw_peak filtered/BH-adjusted to
    significant peaks only (columns chrom, start, end, score, prob,
    center).

    pmv_laplace_tail_tol: "fast mode" for stats.pmv_laplace's z-grid
    integration -- >0.0 stops the z-grid loop early once the remaining
    tail's provable upper bound falls below this tolerance, trading a
    bounded amount of fidelity for speed; 0.0 is exact (identical to R).
    Defaults to stats.PMV_LAPLACE_FAST_TAIL_TOL (validated against real
    dREG peak calls -- see docs/OPTIMIZATION.md for measured numbers);
    pass 0.0 explicitly for the old exact-by-default behavior.

    seed: makes the per-summit p-values reproducible. The QMC integration
    inside stats.pmv_laplace is the only stochastic step in the whole
    pipeline, and it's unseeded by default (fresh OS entropy per call) --
    which keeps the long-validated behavior and keeps a single run from
    looking more exact than it is. With a seed, each block of candidate
    peaks gets an independent stream keyed on its *index in `tasks`*, and
    each pmv_laplace call within it a spawned child of that (see
    rfsplit._next_pmv_rng), so:
      - results don't depend on `cores`, on which worker picked up which
        block, or on completion order -- a per-worker or per-process seed
        would get all three wrong, and a seeded module global would be
        inherited identically by every forked worker;
      - the QMC error stays independent across peaks, which is what lets
        it average out at select_sig_peak's genome-wide BH threshold
        instead of shifting the cut. Keying on peak *content* instead of
        position would break that -- identically-shaped summits would get
        identically perturbed p-values.
    Reproducibility is per-environment and per-configuration, not
    cross-platform; see stats.pmv_laplace's `rng` parameter."""
    chrom_col, start_col, end_col, score_col = dense_infp.columns[:4]
    if not np.isfinite(min_score):
        raise ValueError(
            f"min_score must be finite before peak calling, got {min_score}"
        )

    cor_mat = stats.build_cormat(
        dense_infp[start_col].to_numpy(), dense_infp[score_col].to_numpy()
    )

    if peak_broad is None or len(peak_broad) == 0:
        return None, None
    candidates = peak_broad[peak_broad["max"] >= min_score]
    if len(candidates) == 0:
        return None, None

    dense_sorted = _ensure_sorted_by_chrom_start(dense_infp, chrom_col, start_col)
    block_width = max(1, int(peak_calling_block_width))
    if pmv_laplace_cdf_maxpts is not None:
        pmv_laplace_cdf_maxpts = int(pmv_laplace_cdf_maxpts)
    pmv_laplace_cdf_eps = float(pmv_laplace_cdf_eps)
    pmv_laplace_tail_tol = float(pmv_laplace_tail_tol)
    tasks = list(
        _peak_calling_tasks(
            dense_sorted, candidates, chrom_col, start_col, end_col, block_width
        )
    )
    seed = None if seed is None else int(seed)
    tasks = _attach_seed_keys(tasks, seed)
    logger.info(
        "calling %d broad peaks in %d blocks of up to %d with %d peak-calling process(es) "
        "(pmv_laplace_cdf_maxpts=%s, pmv_laplace_cdf_eps=%g, pmv_laplace_tail_tol=%g, "
        "seed=%s)",
        len(candidates),
        len(tasks),
        block_width,
        cores,
        pmv_laplace_cdf_maxpts,
        pmv_laplace_cdf_eps,
        pmv_laplace_tail_tol,
        "unseeded" if seed is None else seed,
    )
    raw_rows = []
    completed_results = [None] * len(tasks)
    profile_totals = {
        "peaks": 0,
        "seconds": 0.0,
        "find_rf_peaks_seconds": 0.0,
        "pmv_calls": 0,
        "pmv_seconds": 0.0,
        "pmv_cdf_evals": 0,
    }
    completed_blocks = 0
    last_profile_log = time.perf_counter()
    pbar = tqdm(
        total=len(candidates),
        desc="calling peaks",
        unit="peak",
        disable=None if progress else True,
    )
    _init_peak_worker(
        rf_model,
        min_score,
        smoothwidth,
        cor_mat,
        pmv_laplace_cdf_maxpts,
        pmv_laplace_cdf_eps,
        pmv_laplace_tail_tol,
    )
    stats.reset_pmv_laplace_profile()

    def collect_profile(profile):
        for key in profile_totals:
            profile_totals[key] += profile[key]

    def _profile_breakdown():
        # 3-way split of block CPU time: pmv_laplace itself, the rest of
        # find_rf_peaks (smoothing + RF-split merge/split logic + result
        # building), and everything else in the per-block loop (searchsorted/
        # slicing, the skip check, per-peak DataFrame assembly).
        find_rf_peaks_non_pmv = max(
            profile_totals["find_rf_peaks_seconds"] - profile_totals["pmv_seconds"], 0.0
        )
        other_block = max(
            profile_totals["seconds"] - profile_totals["find_rf_peaks_seconds"], 0.0
        )
        return find_rf_peaks_non_pmv, other_block

    def maybe_log_progress(force=False):
        nonlocal last_profile_log
        now = time.perf_counter()
        if not force and now - last_profile_log < 60:
            return
        last_profile_log = now
        find_rf_peaks_non_pmv, other_block = _profile_breakdown()
        # DEBUG, not INFO: this rate-limited (every 60s) progress line is
        # redundant with the "calling peaks" tqdm bar under normal -v/INFO
        # logging -- the one-time summary at the end of call_peaks() (same
        # fields) is what's actually useful at INFO level. Left as a
        # DEBUG-level call rather than deleted so the profiling data is
        # still available if ever needed.
        logger.debug(
            "peak-calling progress: %d/%d blocks, %d peaks profiled, %.2fs block CPU, "
            "%.2fs in %d pmv_laplace call(s) / %d CDF eval(s), %.2fs non-pmv find_rf_peaks, "
            "%.2fs other block overhead",
            completed_blocks,
            len(tasks),
            profile_totals["peaks"],
            profile_totals["seconds"],
            profile_totals["pmv_seconds"],
            profile_totals["pmv_calls"],
            profile_totals["pmv_cdf_evals"],
            find_rf_peaks_non_pmv,
            other_block,
        )

    if cores and cores > 1 and len(tasks) > 1:
        try:
            with ProcessPoolExecutor(
                max_workers=cores,
                initializer=_init_peak_worker,
                initargs=(
                    rf_model,
                    min_score,
                    smoothwidth,
                    cor_mat,
                    pmv_laplace_cdf_maxpts,
                    pmv_laplace_cdf_eps,
                    pmv_laplace_tail_tol,
                ),
            ) as pool:
                futures = {
                    pool.submit(_call_peak_block, task): idx
                    for idx, task in enumerate(tasks)
                }
                for future in as_completed(futures):
                    idx = futures[future]
                    task = tasks[idx]
                    result, profile = future.result()
                    collect_profile(profile)
                    completed_blocks += 1
                    completed_results[idx] = result
                    pbar.update(len(task[1]))
                    maybe_log_progress()
        except (OSError, NotImplementedError) as e:
            logger.warning(
                "parallel peak calling unavailable (%s); falling back to serial", e
            )
            for idx, task in enumerate(tasks):
                result, profile = _call_peak_block(task)
                collect_profile(profile)
                completed_blocks += 1
                completed_results[idx] = result
                pbar.update(len(task[1]))
                maybe_log_progress()
    else:
        for idx, task in enumerate(tasks):
            result, profile = _call_peak_block(task)
            collect_profile(profile)
            completed_blocks += 1
            completed_results[idx] = result
            pbar.update(len(task[1]))
            maybe_log_progress()
    pbar.close()
    raw_rows = [result for result in completed_results if result is not None]
    find_rf_peaks_non_pmv, other_block = _profile_breakdown()
    logger.info(
        "peak-calling profile: %.2fs block CPU time, %.2fs in %d pmv_laplace call(s) / "
        "%d CDF eval(s), %.2fs non-pmv find_rf_peaks, %.2fs other block overhead",
        profile_totals["seconds"],
        profile_totals["pmv_seconds"],
        profile_totals["pmv_calls"],
        profile_totals["pmv_cdf_evals"],
        find_rf_peaks_non_pmv,
        other_block,
    )

    if not raw_rows:
        return None, None
    raw_peak = pd.concat(raw_rows, ignore_index=True)
    raw_peak.columns = [
        "chr",
        "start",
        "end",
        "score",
        "prob",
        "smooth.mode",
        "original.mode",
        "centroid",
    ]

    peak_bed = select_sig_peak(raw_peak, pv_adjust, pv_threshold)
    return raw_peak, peak_bed


def _adjust_pvalues(pvals, method):
    """Multiple-testing p-value adjustment matching R's `stats::p.adjust()`
    and `statsmodels.stats.multitest.multipletests()`, without requiring
    statsmodels. Uses `scipy.stats.false_discovery_control` for BH/BY and
    exact NumPy implementations for Bonferroni/Holm/Hochberg/Hommel."""
    p = np.asarray(pvals, dtype=float)
    n = p.size
    if n == 0:
        return p.copy()
    if np.any(np.isnan(p)):
        return np.full(n, np.nan, dtype=float)

    if method == "fdr_bh":
        return false_discovery_control(p, method="bh")
    if method == "fdr_by":
        return false_discovery_control(p, method="by")
    if method == "bonferroni":
        return np.minimum(p * n, 1.0)
    if method == "holm":
        order = np.argsort(p, kind="mergesort")
        adj = np.maximum.accumulate(p[order] * np.arange(n, 0, -1, dtype=float))
        adj = np.minimum(adj, 1.0)
        out = np.empty(n, dtype=float)
        out[order] = adj
        return out
    if method == "simes-hochberg":
        order = np.argsort(p, kind="mergesort")
        scaled = p[order] * np.arange(n, 0, -1, dtype=float)
        adj = np.minimum.accumulate(scaled[::-1])[::-1]
        adj = np.minimum(adj, 1.0)
        out = np.empty(n, dtype=float)
        out[order] = adj
        return out
    if method == "hommel":
        if n == 1:
            return np.minimum(p, 1.0)
        order = np.argsort(p, kind="mergesort")
        p_sorted = p[order]
        q = np.full(n, np.min(n * p_sorted / np.arange(1, n + 1, dtype=float)))
        pa = q.copy()
        for j in range(n - 1, 1, -1):
            ij = np.arange(0, n - j + 1)
            i2 = np.arange(n - j + 1, n)
            q1 = np.min(j * p_sorted[i2] / np.arange(2, j + 1, dtype=float))
            q[ij] = np.minimum(j * p_sorted[ij], q1)
            q[i2] = q[n - j]
            pa = np.maximum(pa, q)
        pa = np.maximum(pa, p_sorted)
        pa = np.minimum(pa, 1.0)
        out = np.empty(n, dtype=float)
        out[order] = pa
        return out
    raise ValueError(f"unsupported p-value adjustment method: {method!r}")


def select_sig_peak(raw_peak, pv_adjust="fdr", pv_threshold=0.05):
    """BH-FDR (or other R `p.adjust`-compatible method) adjustment of raw
    per-peak p-values across ALL candidate peaks genome-wide, dropping the
    prob==-1 sentinel rows (peaks <5 points wide, no p-value computed) both
    before and by construction from the adjustment."""
    peak_bed = raw_peak[
        ["chr", "start", "end", "score", "prob", "original.mode"]
    ].copy()
    peak_bed.columns = ["chr", "start", "end", "score", "prob", "center"]
    peak_bed = peak_bed[peak_bed["prob"] != -1]

    # Maps R's p.adjust() method names to canonical adjustment names.
    # Only "fdr" (the default, an alias for "BH" in R too) is ever actually
    # used by the real pipeline; the rest are here for completeness.
    method = {
        "fdr": "fdr_bh",
        "BH": "fdr_bh",
        "BY": "fdr_by",
        "bonferroni": "bonferroni",
        "holm": "holm",
        "hochberg": "simes-hochberg",
        "hommel": "hommel",
        "none": None,
    }.get(pv_adjust, pv_adjust)
    if method is not None:
        peak_bed["prob"] = _adjust_pvalues(peak_bed["prob"].to_numpy(), method=method)

    return peak_bed[peak_bed["prob"] <= pv_threshold].reset_index(drop=True)
