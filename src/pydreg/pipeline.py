"""Top-level orchestration mirroring run_dREG.R: io -> infp -> features ->
backend-scoring -> peaks -> output writers. Processes query positions in
backend-sized chunks (see docs/PLANNING.md "Batching") -- this module is
the only one that wires pydreg.io/features/backend/models together and
supplies peaks.py's score_fn callback.
"""

import gc
import logging
import sys
import time
import types
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial

import numba
import numpy as np
from figwig import BigWigReader
import threadpoolctl
from tqdm.auto import tqdm

from . import backend, features, infp, io, peaks, stats
from .models import DREGModel, DREGPeakSplitForest

logger = logging.getLogger(__name__)


@contextmanager
def _timed(name):
    """Logs how long the wrapped phase took -- cheap instrumentation for
    seeing where a run's wall-clock time actually goes."""
    t0 = time.perf_counter()
    yield
    logger.info("%s done in %.2fs", name, time.perf_counter() - t0)


def _iter_score_chunks(bed_df, chrom_col, start_col, chunk):
    """Yields (chrom, positions, centers) once per scoring chunk, flattened
    across every chromosome group in bed_df -- a flat sequence is what
    _score_positions's prefetch loop wants (one uniform "next chunk"
    boundary, including the last-chunk-of-one-chromosome ->
    first-chunk-of-the-next one), rather than a nested per-chromosome loop."""
    for chrom, group in bed_df.groupby(chrom_col, sort=False):
        positions = group.index.to_numpy()
        centers = group[start_col].to_numpy()
        for start in range(0, centers.shape[0], chunk):
            sl = slice(start, start + chunk)
            yield chrom, positions[sl], centers[sl]


def _score_positions(
    bw_plus,
    bw_minus,
    model,
    scorer,
    bed_df,
    chunk,
    progress=False,
    desc="scoring",
):
    """Scores every row of bed_df (columns chrom, start, ... positionally)
    and returns scores in the same row order. Groups by chromosome first
    (only peaks.py's gap-fill/densify steps can produce a multi-chromosome
    bed_df; the initial informative-position scan is already per-run).

    Overlaps each chunk's CPU-bound feature extraction (bigWig I/O +
    binning) with the *previous* chunk's scorer.predict() call, via a
    single background thread one chunk ahead. The overlap relies on
    scorer.predict() releasing the GIL while it blocks on the GPU (true
    for CuPy's device-sync calls) -- on the numpy/sklearn CPU backends
    this prefetch still can't hurt correctness, just may not overlap as
    usefully since there's no GPU wait to hide behind.

    Within each chunk, extract_features_batch processes clusters serially
    (only each cluster's plus/minus reads overlap); --cores parallelizes
    each cluster's binning (features._binned_sums_batch_numba), not the
    clusters themselves or their reads and cumsums. Threading across
    clusters was measured and rejected for its memory cost (see
    docs/OPTIMIZATION.md's "Keeping the GPU busy" section).

    progress: show a tqdm progress bar over positions scored
    (auto-hidden if stdout isn't a terminal).

    Logs accumulated extract_seconds/predict_seconds once at the end (not
    per-chunk -- that would be exactly the kind of noisy progress line
    just demoted to DEBUG elsewhere): extract_seconds is the sum of the
    background thread's own per-chunk timings (nonlocal, but never written
    by more than one thread at a time -- see the prefetch note above);
    predict_seconds is timed on the main thread same as any other call.
    Since the two run concurrently, they don't sum to this call's wall
    time -- that's the whole point, and worth seeing directly rather than
    inferred from GPU-utilization graphs alone."""
    bed_df = bed_df.reset_index(drop=True)
    chrom_col, start_col = bed_df.columns[0], bed_df.columns[1]
    scores = np.empty(len(bed_df))
    extract_seconds = 0.0
    predict_seconds = 0.0

    def extract(item):
        nonlocal extract_seconds
        t0 = time.perf_counter()
        chrom, positions, centers = item
        X = features.extract_features_batch(
            bw_plus,
            bw_minus,
            chrom,
            centers,
            model.window_sizes,
            model.half_n_windows,
        )
        extract_seconds += time.perf_counter() - t0
        return positions, X

    pbar = tqdm(
        total=len(bed_df), desc=desc, unit="pos", disable=None if progress else True
    )
    chunks = _iter_score_chunks(bed_df, chrom_col, start_col, chunk)
    with ThreadPoolExecutor(max_workers=1) as pool:
        next_item = next(chunks, None)
        future = pool.submit(extract, next_item) if next_item is not None else None
        while future is not None:
            positions, X = future.result()

            next_item = next(chunks, None)
            future = pool.submit(extract, next_item) if next_item is not None else None

            t0 = time.perf_counter()
            scores[positions] = scorer.predict(X)
            predict_seconds += time.perf_counter() - t0
            pbar.update(len(positions))
    pbar.close()
    logger.info(
        "%s: %.2fs extracting features, %.2fs in scorer.predict "
        "(these overlap, so they don't sum to this step's wall time)",
        desc,
        extract_seconds,
        predict_seconds,
    )
    return scores


def _check_inputs(readers):
    """Raises ValueError listing every failed io.check_bigwig check across
    `readers` ({path: reader}), mirroring run_dREG.R's stop() on a failed
    check_bigwig."""
    problems = [
        f"{path} {failure}"
        for path, bw in readers.items()
        for failure in io.check_bigwig(bw)
    ]
    if problems:
        raise ValueError(
            "input bigWigs don't look like dREG input (unnormalized, "
            "single-signed, 3'-point read counts):\n  "
            + "\n  ".join(problems)
            + "\nSee https://github.com/Danko-Lab/dREG#data-preparation. "
            "Pass --skip-input-check (check_input=False) to run anyway."
        )


def _resolve_query_chunk(scorer_backend, query_chunk=None):
    if query_chunk is not None:
        return query_chunk
    return backend.DEFAULT_QUERY_CHUNK[scorer_backend]


def _release_gpu_memory(backend_name):
    """Releases cached device allocations held by CuPy/MLX once scoring is
    finished, freeing VRAM / unified memory before CPU-only peak calling."""
    if backend_name == "cupy" and "cupy" in sys.modules:
        try:
            sys.modules["cupy"].get_default_memory_pool().free_all_blocks()
        except Exception:
            logger.debug("CuPy memory pool release failed", exc_info=True)
    elif backend_name == "mlx" and "mlx.core" in sys.modules:
        try:
            mx = sys.modules["mlx.core"]
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
            elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
                mx.metal.clear_cache()
        except Exception:
            logger.debug("MLX cache release failed", exc_info=True)


def _load_models(svr_model_path=None, rf_model_path=None):
    model = (
        DREGModel(svr_model_path)
        if svr_model_path is not None
        else DREGModel.from_pretrained()
    )
    rf_model = (
        DREGPeakSplitForest(rf_model_path)
        if rf_model_path is not None
        else DREGPeakSplitForest.from_pretrained()
    )
    return model, rf_model


def run(
    plus_bw_path,
    minus_bw_path,
    out_prefix,
    backend_name=None,
    svr_model_path=None,
    rf_model_path=None,
    smoothwidth=4,
    pv_adjust="fdr",
    pv_threshold=0.05,
    query_chunk=None,
    cupy_sv_chunk=None,
    mlx_sv_chunk=None,
    tf32=False,
    cores=1,
    peak_calling_block_width=100,
    pmv_laplace_cdf_maxpts=25000,
    pmv_laplace_cdf_eps=1e-3,
    pmv_laplace_tail_tol=stats.PMV_LAPLACE_FAST_TAIL_TOL,
    seed=None,
    check_input=True,
    write_outputs=True,
    progress=False,
    explain_peaks=False,
    explain_method="ig",
    explain_baseline="zero-signal",
    explain_aggregate="sum",
    explain_max_window_size=None,
    explain_save_features=False,
    explain_backend=None,
    explain_float64=False,
):
    """Runs the full dREG peak-calling pipeline on a pair of bigWig files
    and (by default) writes the standard output set alongside `out_prefix`.
    backend_name: None ("auto") or one of "cupy"/"mlx"/"sklearn"/"numpy" --
    see pydreg.backend. svr_model_path/rf_model_path: optional local
    .safetensors[.zst] model files; omitted paths use the pretrained Hugging
    Face weights. progress: show tqdm progress bars for the informative-
    position scan, position scoring, and peak calling (off by default for
    library use; pydreg.cli enables it; auto-hidden if stdout isn't a terminal
    regardless). Returns a dict with dense_infp/raw_peak/peak_bed/min_score
    for programmatic use regardless of write_outputs.

    tf32: let the GPU backends run their main GEMM at TF32 precision where
    the hardware supports it -- faster, but measurably less faithful to
    dREG and GPU-model-dependent; see pydreg.backend.build_scorer.

    cores: one number applied consistently across every parallel stage in
    the pipeline -- peaks.call_peaks's ProcessPoolExecutor (worker
    processes for the final peak-calling stage), numba's thread count for
    the parallelized feature-extraction/informative-position-scanning/
    scoring kernels (features._binned_sums_batch_numba,
    infp._windowed_sums_numba, models._rbf_accumulate), the BLAS thread
    count for the CPU scoring backend's GEMMs (via threadpoolctl -- see
    below), and the worker pool that writes output files concurrently.
    Feature extraction itself (features.extract_features_batch) is
    single-threaded, one reader, regardless of cores -- see that
    function's own docstring for why. Deliberately one knob otherwise, not
    several independently-tunable ones -- a run restricted to N cores in
    one stage but left unrestricted (or serial) in another would both
    undersell available hardware and oversubscribe it, depending on which
    stage you looked at.

    The threadpoolctl call matters on its own: without it, BLAS defaults
    to auto-detecting the machine's core count and ignores `cores`
    entirely, so a run on a shared box that deliberately requests fewer
    cores than the machine has would still have every DREGModel.predict()
    GEMM silently grab every core anyway. Confirmed on real x86/Linux
    hardware (32-core, OpenBLAS via threadpoolctl) that BLAS and numba
    threads genuinely add capacity together here rather than contend for
    it -- max/max was the fastest of every (BLAS threads, numba threads)
    combination tested, not a regression -- so this is a correctness/
    consistency fix for what `cores` means, not a performance workaround;
    see docs/PERF_LOG.md's 2026-08-13 entries for the full sweep. Applied
    process-wide (not as a context manager, matching
    peaks._init_peak_worker's own use of threadpoolctl for the same
    reason) since it should hold for this whole run, not just one call --
    peak-calling's worker processes still independently pin themselves to
    a single BLAS thread each via their own initializer, unaffected by
    this main-process-wide setting.

    seed: makes the run reproducible. Only peak calling is stochastic --
    the informative-position scan, feature extraction, SVR scoring and the
    RF split forest are all deterministic -- so this single value is passed
    straight through to peaks.call_peaks, which is where it's documented
    (including what "reproducible" does and doesn't cover). None (the
    default) leaves the QMC integration unseeded, as it has always been.

    check_input: run io.check_bigwig on both bigWigs first, as run_dREG.R
    does, and raise ValueError if either looks normalized, mixes signs, or
    has region-mapped reads. False skips it (the CLI's --skip-input-check).

    explain_peaks: when True, run exact feature attribution (via
    `kernelexplain`, optional `[explain]` extra) on the called significant
    peaks after peak calling finishes and write `{out_prefix}.dREG.attr.plus.bw`
    and `{out_prefix}.dREG.attr.minus.bw` (plus `.npz` if
    `explain_save_features=True`). Validated up front before scanning so a
    missing dependency or invalid option fails immediately."""
    if explain_peaks:
        from . import explain as _explain

        _explain.validate_explain_options(
            backend_name=(
                explain_backend if explain_backend is not None else backend_name
            ),
            method=explain_method,
            baseline=explain_baseline,
            aggregate=explain_aggregate,
            max_window_size=explain_max_window_size,
        )

    numba.set_num_threads(cores)
    threadpoolctl.threadpool_limits(limits=cores)
    io.set_reader_threads(cores)
    bw_plus = BigWigReader(plus_bw_path)
    bw_minus = BigWigReader(minus_bw_path)
    if check_input:
        _check_inputs({plus_bw_path: bw_plus, minus_bw_path: bw_minus})

    logger.info("loading models...")
    with _timed("loading models"):
        model, rf_model = _load_models(svr_model_path, rf_model_path)
    scorer = backend.build_scorer(
        model, backend_name, cupy_sv_chunk=cupy_sv_chunk, mlx_sv_chunk=mlx_sv_chunk,
        tf32=tf32,
    )
    chunk = _resolve_query_chunk(scorer.backend, query_chunk)
    logger.info(
        "using %s backend (query_chunk=%d%s)",
        scorer.backend, chunk, ", TF32 GEMMs" if scorer.tf32 else "",
    )

    logger.info("scanning informative positions...")
    with _timed("scanning informative positions"):
        infp_bed = infp.get_informative_positions(
            bw_plus, bw_minus, progress=progress
        )
    logger.info("%d informative positions found", len(infp_bed))

    logger.info("scoring informative positions...")
    with _timed("scoring informative positions"):
        infp_bed["score"] = _score_positions(
            bw_plus,
            bw_minus,
            model,
            scorer,
            infp_bed,
            chunk,
            progress=progress,
            desc="scoring informative positions",
        )

    # On GPU backends (cupy/mlx), the first-batch smoke test has already run
    # and validated during informative-position scoring above, and the GPU
    # scorer holds its own float32 device weights. Drop the 1.62 GiB host
    # float64 SV weights now (keeping only the tiny zoom-layout metadata
    # needed by extract_features_batch) so peak host RSS during get_dense_infp
    # is ~1.6 GiB lower.
    if scorer.backend in ("cupy", "mlx") and len(infp_bed) > 0:
        feature_layout = types.SimpleNamespace(
            window_sizes=model.window_sizes,
            half_n_windows=model.half_n_windows,
        )
        model._scorer_cache.clear()
        del model
        model = feature_layout
        gc.collect()

    def score_fn(bed_df, desc="scoring"):
        return _score_positions(
            bw_plus,
            bw_minus,
            model,
            scorer,
            bed_df,
            chunk,
            progress=progress,
            desc=desc,
        )

    logger.info("densifying and merging into broad peaks...")
    # Hand ownership of infp_bed to get_dense_infp (dropping pipeline.run's
    # local reference) so get_dense_infp can free it immediately after
    # building newinfp, before sorting and 10bp densification.
    infp_bed_box = [infp_bed]
    del infp_bed
    with _timed("densifying and merging into broad peaks"):
        dense_infp, peak_broad, min_score = peaks.get_dense_infp(
            infp_bed_box.pop(), score_fn
        )
    logger.info(
        "min_score=%.4f, %d dense positions, %s broad peaks",
        min_score,
        len(dense_infp),
        "0" if peak_broad is None else len(peak_broad),
    )

    # Scoring is finished; drop the remaining scorer / model references and
    # release any GPU allocator caches before peak calling forks workers.
    backend_used = scorer.backend
    del score_fn, scorer, model
    gc.collect()
    _release_gpu_memory(backend_used)

    logger.info("calling peaks...")
    with _timed("calling peaks"):
        raw_peak, peak_bed = peaks.call_peaks(
            dense_infp,
            peak_broad,
            min_score,
            rf_model,
            smoothwidth=smoothwidth,
            pv_adjust=pv_adjust,
            pv_threshold=pv_threshold,
            progress=progress,
            cores=cores,
            peak_calling_block_width=peak_calling_block_width,
            pmv_laplace_cdf_maxpts=pmv_laplace_cdf_maxpts,
            pmv_laplace_cdf_eps=pmv_laplace_cdf_eps,
            pmv_laplace_tail_tol=pmv_laplace_tail_tol,
            seed=seed,
        )
    logger.info(
        "%s raw candidate peaks, %s significant",
        "0" if raw_peak is None else len(raw_peak),
        "0" if peak_bed is None else len(peak_bed),
    )

    if write_outputs:
        with _timed("writing outputs"):
            _write_outputs(
                out_prefix, bw_plus, dense_infp, raw_peak, peak_bed, cores=cores
            )

    result = {
        "dense_infp": dense_infp,
        "raw_peak": raw_peak,
        "peak_bed": peak_bed,
        "min_score": min_score,
    }

    if explain_peaks:
        from . import explain as _explain

        if peak_bed is None or len(peak_bed) == 0:
            logger.warning("no significant peaks called; skipping peak attribution")
            result["peak_attributions"] = None
        else:
            logger.info("explaining %d significant peaks...", len(peak_bed))
            with _timed("explaining peaks"):
                svr_model = (
                    DREGModel(svr_model_path)
                    if svr_model_path is not None
                    else DREGModel.from_pretrained()
                )
                result["peak_attributions"] = _explain.explain_from_readers(
                    bw_plus,
                    bw_minus,
                    svr_model,
                    peak_bed,
                    out_prefix=out_prefix,
                    method=explain_method,
                    baseline=explain_baseline,
                    aggregate=explain_aggregate,
                    max_window_size=explain_max_window_size,
                    save_features=explain_save_features,
                    backend_name=(
                        explain_backend
                        if explain_backend is not None
                        else backend_name
                    ),
                    float64=explain_float64,
                    query_chunk=query_chunk,
                    cupy_sv_chunk=cupy_sv_chunk,
                    tf32=tf32,
                    cores=cores,
                    write_outputs=write_outputs,
                    progress=progress,
                    release_host_sv=True,
                )

    return result


def _write_outputs(out_prefix, bw_plus, dense_infp, raw_peak, peak_bed, cores=1):
    """Writes the standard output set. Informative-position scores are
    written only as `.bw` -- the `.bed.gz` version was dropped: it
    duplicated the same data purely for debugging, was never read back in
    anywhere, and (being by far the largest output, one row per
    informative/gap-filled/densified position genome-wide) dominated this
    step's wall time for a file most runs never actually looked at.

    Every remaining file is independent of every other (distinct source
    DataFrame or a read-only slice of one, distinct output path), and
    neither io.write_bed_gz nor io.write_bigwig mutates its input
    DataFrame in place, so every write below is safe to run concurrently
    with every other, including the `.bed.gz`/`.bw` pairs that share
    score_bed/prob_bed as a read-only source.

    Dispatched via ThreadPoolExecutor: both zlib BGZF compression and
    figwig.BigWigWriter release the GIL, so running all writes in threads
    avoids pickling the multi-million-row `infp_out` DataFrame across a
    ProcessPoolExecutor pipe and avoids forking from a multi-threaded
    process."""
    sizes = bw_plus.chrom_sizes
    chrom_col, start_col, end_col = dense_infp.columns[:3]

    # Only the written files are restricted to chromosome bounds; the
    # in-memory results keep R's out-of-range gap-filled positions (see
    # io.restrict_to_chrom_bounds and GitHub issue #40).
    infp_out = io.restrict_to_chrom_bounds(
        dense_infp[[chrom_col, start_col, end_col, "score", "infp"]],
        sizes,
        label="informative/gap-filled positions",
    )
    bedgz_tasks = []
    # Split figwig's internal compression threads across the concurrent
    # bigWig writers so they share the pipeline-wide `cores` budget.
    n_bw_tracks = 3 if (peak_bed is not None and len(peak_bed) > 0) else 1
    bw_n_jobs = max(1, cores // min(cores, n_bw_tracks)) if cores > 1 else 1
    bigwig_tasks = [
        partial(
            io.write_bigwig,
            f"{out_prefix}.dREG.infp.bw",
            sizes,
            infp_out,
            value_col="score",
            n_jobs=bw_n_jobs,
        ),
    ]

    # run_dREG.R writes raw_peak[raw_peak$prob != -1, ]: the prob == -1
    # sentinel rows (peaks too narrow for a p-value) never reach the file,
    # though they stay in the in-memory result, as they do in R.
    raw_out = None if raw_peak is None else raw_peak[raw_peak["prob"] != -1]
    raw_out = io.restrict_to_chrom_bounds(
        raw_out, sizes, clip=True, label="raw peaks"
    )
    peak_bed = io.restrict_to_chrom_bounds(
        peak_bed, sizes, clip=True, label="significant peaks"
    )
    if raw_out is not None and len(raw_out) > 0:
        bedgz_tasks.append(
            partial(io.write_bed_gz, raw_out, f"{out_prefix}.dREG.raw.peak.bed.gz")
        )

    if peak_bed is not None and len(peak_bed) > 0:
        bedgz_tasks.append(
            partial(io.write_bed_gz, peak_bed, f"{out_prefix}.dREG.peak.full.bed.gz")
        )

        score_bed = peak_bed[["chr", "start", "end", "score"]]
        bedgz_tasks.append(
            partial(io.write_bed_gz, score_bed, f"{out_prefix}.dREG.peak.score.bed.gz")
        )
        bigwig_tasks.append(
            partial(
                io.write_bigwig,
                f"{out_prefix}.dREG.peak.score.bw",
                sizes,
                score_bed,
                value_col="score",
                n_jobs=bw_n_jobs,
            )
        )

        prob_bed = peak_bed[["chr", "start", "end", "prob"]].copy()
        prob_bed["prob"] = 1 - prob_bed["prob"]
        bedgz_tasks.append(
            partial(io.write_bed_gz, prob_bed, f"{out_prefix}.dREG.peak.prob.bed.gz")
        )
        bigwig_tasks.append(
            partial(
                io.write_bigwig,
                f"{out_prefix}.dREG.peak.prob.bw",
                sizes,
                prob_bed,
                value_col="prob",
                n_jobs=bw_n_jobs,
            )
        )

    all_tasks = bigwig_tasks + bedgz_tasks
    with ThreadPoolExecutor(
        max_workers=max(1, min(cores, len(all_tasks)))
    ) as thread_pool:
        futures = [thread_pool.submit(task) for task in all_tasks]
        for future in futures:
            future.result()
