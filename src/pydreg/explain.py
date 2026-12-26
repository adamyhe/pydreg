"""Exact feature attribution and genomic bigWig projection for dREG models,
powered by `kernelexplain` (optional `[explain]` extra).

`DREGModel` runs a two-stage pipeline for every query center:
- Stage A (`pydreg.features`): counts reads in 5 nested zoom scales across both
  strands (360 bins total) and applies per-zoom, per-strand `_logistic_scale`.
- Stage B (`pydreg.models`): z-score scaling `(x - x_center) / x_scale`, RBF
  SVR dual sum (605,187 SVs), and affine output un-scaling `y * y_scale +
  y_center`.

Attribution operates in Stage-A (post-logistic-scale) feature space because
`_logistic_scale(b)` is homogeneous of degree 0 for all `t > 0`, so straight-
line Integrated Gradients in raw read-count space is constant on `(0, 1]` with
a discontinuity at `t = 0`. In Stage-A space (`x in [0.01, 1]^360`), the path
is smooth and `kernelexplain` evaluates exact closed-form RBF Integrated
Gradients (`erfcx`) and DeepLIFT with zero quadrature approximation error.

The physically meaningful silent-genome baseline (`baseline="zero-signal"`) is
`np.full(n_features, features.VAL_AT_MIN)` (0.01 everywhere, the exact output
of `_logistic_scale(0)`), not 0.0.

Per-locus `(N, 360)` attributions are projected onto strand-specific genomic
bigWig tracks (`{out_prefix}.dREG.attr.plus.bw`,
`{out_prefix}.dREG.attr.minus.bw`) as per-base-pair attribution density
(`phi / W_z` across each `W_z`-bp bin) via an O(M log M) Numba sweep-line,
preserving exact integral completeness without ever materializing dense
chromosome-length arrays.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import gc
import logging
import os
import time

import numba
import numpy as np
import pandas as pd
import threadpoolctl
from tqdm.auto import tqdm

from . import __version__, backend, features, io
from ._numba_guard import parallel_guard
from .models import DREGModel

logger = logging.getLogger(__name__)

DEFAULT_EXPLAIN_QUERY_CHUNK = {"cupy": 1024, "cpu": 1024}
EXPLAIN_METHODS = ("ig", "deeplift")
EXPLAIN_BASELINES = ("zero-signal", "mean")
EXPLAIN_AGGREGATES = ("sum", "mean")

FLOAT64_COMPLETENESS_ATOL = 1e-6
FLOAT32_COMPLETENESS_ATOL = 2e-3
TF32_COMPLETENESS_ATOL = 1e-2


def _require_kernelexplain():
    """Lazily import `kernelexplain` with an actionable install message."""
    try:
        import kernelexplain as ke
    except ModuleNotFoundError as exc:
        raise ImportError(
            "kernelexplain is required for pydreg explain / --explain-peaks; "
            "install it with `pip install 'pydreg[explain]'` "
            "(or `uv sync --extra explain`)."
        ) from exc
    return ke


def resolve_explain_backend(backend_name=None):
    """Map a pydreg/explain backend name to kernelexplain's `'cupy'` or `'cpu'`.

    - `None` or `'auto'`: uses `'cupy'` if CUDA is available through CuPy,
      otherwise `'cpu'` (parallel Numba).
    - `'cupy'`: requires a usable CUDA GPU via CuPy (raises
      `backend.BackendUnavailable` otherwise).
    - `'cpu'`, `'numpy'`, `'sklearn'`: uses kernelexplain's `'cpu'` backend.
    - `'mlx'`: raises `backend.BackendUnavailable` (not yet supported by
      kernelexplain).
    """
    ke = _require_kernelexplain()
    if backend_name is None or backend_name == "auto":
        return "cupy" if ke.cupy_available() else "cpu"
    if backend_name == "cupy":
        if not ke.cupy_available():
            raise backend.BackendUnavailable(
                "cupy backend requested for explain, but CuPy/CUDA is not available; "
                "install 'pydreg[gpu]' on a CUDA host or use --backend cpu"
            )
        return "cupy"
    if backend_name in ("cpu", "numpy", "sklearn"):
        return "cpu"
    if backend_name == "mlx":
        raise backend.BackendUnavailable(
            "kernelexplain does not support the mlx backend; use --backend auto "
            "or --backend cpu (or pass --explain-backend cpu with --explain-peaks)"
        )
    raise ValueError(
        f"unknown explain backend {backend_name!r}, expected one of "
        "['auto', 'cupy', 'cpu', 'numpy']"
    )


def validate_explain_options(
    *,
    backend_name=None,
    method="ig",
    baseline="zero-signal",
    aggregate="sum",
    max_window_size=None,
):
    """Validate explain options up front (including kernelexplain availability)
    and return the resolved kernelexplain backend (`'cupy'` or `'cpu'`)."""
    if method == "shapley":
        raise ValueError(
            "method='shapley' is not supported for dREG models: exact product-kernel "
            "Shapley scales as O(n_sv * D^2) (~7.8e10 ops per position for 605k SVs x "
            "360 features). Use method='ig' (default) or method='deeplift'."
        )
    if method not in EXPLAIN_METHODS:
        raise ValueError(
            f"unknown explain method {method!r}, expected one of {list(EXPLAIN_METHODS)}"
        )
    if isinstance(baseline, str) and baseline not in EXPLAIN_BASELINES:
        raise ValueError(
            f"unknown explain baseline {baseline!r}, expected one of "
            f"{list(EXPLAIN_BASELINES)} or a 1D array"
        )
    if aggregate not in EXPLAIN_AGGREGATES:
        raise ValueError(
            f"unknown aggregate {aggregate!r}, expected one of {list(EXPLAIN_AGGREGATES)}"
        )
    if max_window_size is not None and int(max_window_size) <= 0:
        raise ValueError(f"max_window_size must be positive, got {max_window_size!r}")
    return resolve_explain_backend(backend_name)


def to_kernel_model(dreg_model):
    """Wrap a `DREGModel` into an exact `kernelexplain.KernelModel` IR."""
    ke = _require_kernelexplain()
    return ke.KernelModel(
        support_vectors=dreg_model.SV,
        dual_coef=dreg_model.coefs,
        intercept=-dreg_model.rho,
        kernel=ke.KernelSpec(kind="rbf", gamma=dreg_model.gamma),
        input_transform=ke.AffineTransform(
            shift=dreg_model.x_center,
            scale=dreg_model.x_scale,
        ),
        output_link=ke.OutputLink(
            kind="affine",
            y_scale=dreg_model.y_scale,
            y_center=dreg_model.y_center,
        ),
        squeeze_output=True,
    )


def zero_signal_baseline(dreg_model):
    """Exact Stage-A feature vector for a silent (all-zero-read) genomic locus.

    `_logistic_scale(zeros)` evaluates to `features.VAL_AT_MIN` (0.01) for
    every bin rather than 0.0, so using 0.01 stays inside the model's Stage-A
    feature domain `[0.01, 1]`.
    """
    return np.full(dreg_model.n_features, features.VAL_AT_MIN, dtype=np.float64)


def _is_int_like(val):
    try:
        f = float(val)
    except (TypeError, ValueError):
        return False
    return np.isfinite(f) and f == int(f)


def load_loci(loci, step=None):
    """Load query genomic loci as a DataFrame with columns `['chrom', 'center']`.

    `loci` may be a path to a BED / `.bed.gz` / TSV file or an existing
    DataFrame (such as `pipeline.run`'s `peak_bed`).

    Center selection when `step is None`:
    - If a named `'center'` column is present, use it directly.
    - Else if a headerless BED has >= 6 columns and column 5 holds integer-
      valued coordinates within `[start, end]` on every row (the schema of
      `*.dREG.peak.full.bed.gz`), use column 5 as the peak center.
    - Otherwise (standard BED3/BED4/BED6), use the interval midpoint
      `(start + end) // 2`.

    When `step` is set (a positive integer bp stride), each `[start, end)`
    interval is tiled with centers `start, start + step, ... < end`.
    """
    if step is not None:
        step = int(step)
        if step <= 0:
            raise ValueError(f"step must be positive, got {step}")

    if isinstance(loci, pd.DataFrame):
        df = loci.copy()
        has_header = True
    else:
        try:
            df = pd.read_csv(
                loci, sep="\t", header=None, comment="#", compression="infer"
            )
        except pd.errors.EmptyDataError:
            return pd.DataFrame(
                {"chrom": pd.Series(dtype=object), "center": pd.Series(dtype=np.int64)}
            )
        if len(df) == 0:
            return pd.DataFrame(
                {"chrom": pd.Series(dtype=object), "center": pd.Series(dtype=np.int64)}
            )
        if df.shape[1] < 2:
            raise ValueError(
                f"loci file {loci!r} must have at least 2 tab-separated columns"
            )
        # Auto-detect optional header row when column 1 is non-integer.
        has_header = not _is_int_like(df.iloc[0, 1])
        if has_header:
            df = pd.read_csv(
                loci, sep="\t", header=0, comment="#", compression="infer"
            )

    if len(df) == 0:
        return pd.DataFrame(
            {"chrom": pd.Series(dtype=object), "center": pd.Series(dtype=np.int64)}
        )

    chrom_col = df.columns[0]
    chroms = df[chrom_col].astype(str).to_numpy()

    if step is not None:
        if df.shape[1] < 3:
            raise ValueError("--step tiling requires BED intervals (chrom, start, end)")
        starts = df.iloc[:, 1].to_numpy(dtype=np.int64)
        ends = df.iloc[:, 2].to_numpy(dtype=np.int64)
        out_chroms = []
        out_centers = []
        for chrom, s, e in zip(chroms, starts, ends):
            if e <= s:
                continue
            pts = np.arange(s, e, step, dtype=np.int64)
            out_chroms.append(np.full(len(pts), chrom, dtype=object))
            out_centers.append(pts)
        if not out_centers:
            return pd.DataFrame(
                {"chrom": pd.Series(dtype=object), "center": pd.Series(dtype=np.int64)}
            )
        return pd.DataFrame(
            {
                "chrom": np.concatenate(out_chroms),
                "center": np.concatenate(out_centers),
            }
        )

    if has_header and "center" in df.columns:
        centers = np.rint(df["center"].to_numpy(dtype=np.float64)).astype(np.int64)
        return pd.DataFrame({"chrom": chroms, "center": centers})

    if df.shape[1] == 2:
        centers = np.rint(df.iloc[:, 1].to_numpy(dtype=np.float64)).astype(np.int64)
        return pd.DataFrame({"chrom": chroms, "center": centers})

    starts = df.iloc[:, 1].to_numpy(dtype=np.int64)
    ends = df.iloc[:, 2].to_numpy(dtype=np.int64)

    # Detect headerless `*.dREG.peak.full.bed.gz` (chrom, start, end, score,
    # prob, center) without misclassifying standard BED6 (where col 5 is strand).
    if df.shape[1] >= 6:
        col5 = pd.to_numeric(df.iloc[:, 5], errors="coerce")
        if col5.notna().all():
            vals5 = col5.to_numpy(dtype=np.float64)
            if (
                np.all(np.isfinite(vals5))
                and np.all(vals5 == np.floor(vals5))
                and np.all((vals5 >= starts) & (vals5 <= ends))
            ):
                return pd.DataFrame(
                    {"chrom": chroms, "center": vals5.astype(np.int64)}
                )

    centers = (starts + ends) // 2
    return pd.DataFrame({"chrom": chroms, "center": centers})


def _resolve_reference_vector(baseline, dreg_model):
    """Resolve `baseline` to a 1D float64 vector in raw Stage-A feature space."""
    if isinstance(baseline, str):
        if baseline == "zero-signal":
            return zero_signal_baseline(dreg_model)
        if baseline == "mean":
            sv_mean = np.mean(dreg_model.SV, axis=0, dtype=np.float64)
            return sv_mean * dreg_model.x_scale + dreg_model.x_center
        raise ValueError(
            f"unknown explain baseline {baseline!r}, expected one of "
            f"{list(EXPLAIN_BASELINES)} or a 1D array"
        )
    ref = np.asarray(baseline, dtype=np.float64).ravel()
    if ref.shape != (dreg_model.n_features,):
        raise ValueError(
            f"baseline length {ref.shape[0]} != model n_features {dreg_model.n_features}"
        )
    return ref


def _iter_loci_chunks(loci_df, chunk):
    """Yield `(chrom, row_indices, centers)` chunks grouped by chromosome."""
    for chrom, group in loci_df.groupby("chrom", sort=False):
        row_idx = group.index.to_numpy()
        centers = group["center"].to_numpy(dtype=np.int64)
        for start in range(0, centers.shape[0], chunk):
            sl = slice(start, start + chunk)
            yield chrom, row_idx[sl], centers[sl]


def explain_positions(
    bw_plus,
    bw_minus,
    dreg_model,
    loci_df,
    *,
    method="ig",
    baseline="zero-signal",
    backend_name=None,
    float64=False,
    query_chunk=None,
    cupy_sv_chunk=None,
    tf32=False,
    progress=False,
    release_host_sv=False,
):
    """Compute exact Stage-A feature attributions `(N, n_features)` for every
    row of `loci_df` (columns `['chrom', 'center']`).

    Overlaps bigWig feature extraction for chunk `k + 1` on a background thread
    with `KernelExplainer.explain()` for chunk `k`, validates completeness on
    the first batch against `DREGModel.predict()`, and frees GPU device memory
    on exit via `KernelExplainer.close()`.

    Returns `(attributions, scores, baseline_score)` where `attributions` has
    shape `(len(loci_df), n_features)` and `scores = baseline_score +
    attributions.sum(axis=1)`.
    """
    ke = _require_kernelexplain()
    resolved = validate_explain_options(
        backend_name=backend_name,
        method=method,
        baseline=baseline,
    )
    dtype = "float64" if (resolved == "cpu" or float64) else "float32"
    chunk = (
        int(query_chunk)
        if query_chunk is not None
        else DEFAULT_EXPLAIN_QUERY_CHUNK[resolved]
    )
    if chunk <= 0:
        raise ValueError(f"query_chunk must be positive, got {chunk}")

    loci_df = loci_df.reset_index(drop=True)
    n_loci = len(loci_df)
    n_features = dreg_model.n_features
    ref_vec = _resolve_reference_vector(baseline, dreg_model)
    baseline_score = float(dreg_model.predict(ref_vec[None, :])[0])

    if n_loci == 0:
        return (
            np.empty((0, n_features), dtype=np.float64),
            np.empty((0,), dtype=np.float64),
            baseline_score,
        )

    km = to_kernel_model(dreg_model)
    window_sizes = dreg_model.window_sizes
    half_n_windows = dreg_model.half_n_windows
    if tf32 and resolved != "cupy":
        logger.warning("--tf32 only affects the cupy backend; ignored for %s", resolved)

    explainer = ke.KernelExplainer(
        km,
        backend=resolved,
        dtype=dtype,
        sv_chunk=cupy_sv_chunk,
        tf32=tf32,
    )
    logger.info(
        "using kernelexplain %s backend (dtype=%s, sv_chunk=%d, query_chunk=%d%s)",
        explainer.backend,
        explainer.dtype,
        explainer.sv_chunk,
        chunk,
        ", TF32 GEMMs" if (resolved == "cupy" and tf32) else "",
    )

    if resolved == "cupy":
        smoke_atol = (
            TF32_COMPLETENESS_ATOL
            if tf32
            else (FLOAT64_COMPLETENESS_ATOL if float64 else FLOAT32_COMPLETENESS_ATOL)
        )
    else:
        smoke_atol = FLOAT64_COMPLETENESS_ATOL

    attributions = np.empty((n_loci, n_features), dtype=np.float64)
    extract_seconds = 0.0
    explain_seconds = 0.0
    validated = False
    validation_model = dreg_model

    def extract(item):
        nonlocal extract_seconds
        t0 = time.perf_counter()
        chrom, row_idx, centers = item
        X = features.extract_features_batch(
            bw_plus,
            bw_minus,
            chrom,
            centers,
            window_sizes,
            half_n_windows,
        )
        extract_seconds += time.perf_counter() - t0
        return row_idx, X

    pbar = tqdm(
        total=n_loci,
        desc=f"explaining ({method})",
        unit="pos",
        disable=None if progress else True,
    )
    try:
        with explainer:
            chunks = _iter_loci_chunks(loci_df, chunk)
            with ThreadPoolExecutor(max_workers=1) as pool:
                next_item = next(chunks, None)
                future = (
                    pool.submit(extract, next_item) if next_item is not None else None
                )
                while future is not None:
                    row_idx, X = future.result()

                    next_item = next(chunks, None)
                    future = (
                        pool.submit(extract, next_item)
                        if next_item is not None
                        else None
                    )

                    t0 = time.perf_counter()
                    guard = parallel_guard() if resolved == "cpu" else nullcontext()
                    with guard:
                        phi = explainer.explain(
                            X,
                            reference=ref_vec,
                            method=method,
                            space="output",
                            batch_size=min(chunk, len(X)),
                        )
                    explain_seconds += time.perf_counter() - t0

                    if not validated:
                        n_check = min(len(X), 8)
                        pred_ref = validation_model.predict(X[:n_check])
                        expected_delta = pred_ref - baseline_score
                        got_delta = phi[:n_check].sum(axis=1)
                        if not np.all(np.isfinite(phi[:n_check])) or not np.allclose(
                            got_delta,
                            expected_delta,
                            rtol=smoke_atol,
                            atol=smoke_atol,
                        ):
                            max_err = float(np.max(np.abs(got_delta - expected_delta)))
                            raise backend.BackendUnavailable(
                                f"kernelexplain {resolved} backend failed first-batch "
                                f"completeness check (max_abs_diff={max_err:.6g}, "
                                f"atol={smoke_atol:g}); try --float64 or --backend cpu"
                            )
                        validated = True
                        validation_model = None
                        if release_host_sv and resolved == "cupy":
                            n_sv = km.n_support
                            dreg_model.SV = None
                            dreg_model._scorer_cache.clear()
                            # Keep km.n_support intact with a 0-copy broadcast
                            # view (RBF CuPy only reads km.support_vectors.shape
                            # after upload; actual weights live on GPU).
                            km.support_vectors = np.broadcast_to(
                                np.zeros((1, n_features), dtype=np.float32),
                                (n_sv, n_features),
                            )
                            gc.collect()

                    attributions[row_idx] = phi
                    pbar.update(len(row_idx))
    finally:
        pbar.close()

    logger.info(
        "explain (%s): %.2fs extracting features, %.2fs in kernelexplain "
        "(these overlap, so they don't sum to wall time)",
        method,
        extract_seconds,
        explain_seconds,
    )
    scores = baseline_score + attributions.sum(axis=1)
    return attributions, scores, baseline_score


@numba.njit(cache=True)
def _collect_strand_events_numba(
    centers,
    strand_attr,
    window_sizes,
    half_n_windows,
    chrom_size,
    max_window_size,
    use_mean,
):
    """Expand `(n_loci, n_per_strand)` bin attributions into unsorted sweep-line
    events `(pos, delta_val, delta_bin, delta_locus)` clamped to `[0, chrom_size)`.

    Matches `features.extract_features`'s exact bin layout: no center bin,
    `H` left bins `[center - W*H, center)` (far -> near) and `H` right bins
    `[center + 1, center + 1 + W*H)` (near -> far) for each zoom `(W, H)`.
    """
    n_loci = centers.shape[0]
    n_zooms = window_sizes.shape[0]

    n_bins_included = 0
    eff_max_dist = 0
    for z in range(n_zooms):
        W = window_sizes[z]
        H = half_n_windows[z]
        if max_window_size <= 0 or W <= max_window_size:
            n_bins_included += 2 * H
            span = W * H
            if span > eff_max_dist:
                eff_max_dist = span

    max_events = 2 * n_loci * n_bins_included + (4 * n_loci if use_mean else 0)
    pos = np.empty(max_events, dtype=np.int64)
    dval = np.empty(max_events, dtype=np.float64)
    dbin = np.empty(max_events, dtype=np.int32)
    dlocus = np.empty(max_events, dtype=np.int32)

    m = 0
    for i in range(n_loci):
        c = centers[i]
        col = 0
        for z in range(n_zooms):
            W = window_sizes[z]
            H = half_n_windows[z]
            if max_window_size > 0 and W > max_window_size:
                col += 2 * H
                continue
            inv_w = 1.0 / np.float64(W)
            span = W * H

            # H left bins: [c - span + h*W, c - span + (h+1)*W)
            base_left = c - span
            for h in range(H):
                v = strand_attr[i, col + h] * inv_w
                if v != 0.0:
                    lo = base_left + h * W
                    hi = lo + W
                    if lo < 0:
                        lo = 0
                    if hi > chrom_size:
                        hi = chrom_size
                    if hi > lo:
                        pos[m] = lo
                        dval[m] = v
                        dbin[m] = 1
                        dlocus[m] = 0
                        m += 1
                        pos[m] = hi
                        dval[m] = -v
                        dbin[m] = -1
                        dlocus[m] = 0
                        m += 1

            # H right bins: [c + 1 + h*W, c + 1 + (h+1)*W)
            base_right = c + 1
            for h in range(H):
                v = strand_attr[i, col + H + h] * inv_w
                if v != 0.0:
                    lo = base_right + h * W
                    hi = lo + W
                    if lo < 0:
                        lo = 0
                    if hi > chrom_size:
                        hi = chrom_size
                    if hi > lo:
                        pos[m] = lo
                        dval[m] = v
                        dbin[m] = 1
                        dlocus[m] = 0
                        m += 1
                        pos[m] = hi
                        dval[m] = -v
                        dbin[m] = -1
                        dlocus[m] = 0
                        m += 1

            col += 2 * H

        if use_mean and eff_max_dist > 0:
            # Union of all included bins for locus i is [c - eff_max_dist, c)
            # union [c + 1, c + 1 + eff_max_dist).
            lo_l = c - eff_max_dist
            hi_l = c
            if lo_l < 0:
                lo_l = 0
            if hi_l > chrom_size:
                hi_l = chrom_size
            if hi_l > lo_l:
                pos[m] = lo_l
                dval[m] = 0.0
                dbin[m] = 0
                dlocus[m] = 1
                m += 1
                pos[m] = hi_l
                dval[m] = 0.0
                dbin[m] = 0
                dlocus[m] = -1
                m += 1

            lo_r = c + 1
            hi_r = c + 1 + eff_max_dist
            if lo_r < 0:
                lo_r = 0
            if hi_r > chrom_size:
                hi_r = chrom_size
            if hi_r > lo_r:
                pos[m] = lo_r
                dval[m] = 0.0
                dbin[m] = 0
                dlocus[m] = 1
                m += 1
                pos[m] = hi_r
                dval[m] = 0.0
                dbin[m] = 0
                dlocus[m] = -1
                m += 1

    return pos[:m], dval[:m], dbin[:m], dlocus[:m]


@numba.njit(cache=True)
def _sweep_intervals_numba(pos, dval, dbin, dlocus, use_mean):
    """Single linear sweep over coordinate-sorted events, returning coalesced
    non-overlapping piecewise-constant intervals `(starts, ends, values)`.

    Tracks an integer `active_bins` count and resets `cur_val = 0.0` whenever
    `active_bins == 0` so floating-point cancellation never drifts across a
    chromosome.
    """
    m = pos.shape[0]
    starts = np.empty(m, dtype=np.int64)
    ends = np.empty(m, dtype=np.int64)
    values = np.empty(m, dtype=np.float64)
    out_n = 0

    cur_val = 0.0
    active_bins = 0
    active_loci = 0
    idx = 0
    while idx < m:
        p = pos[idx]
        while idx < m and pos[idx] == p:
            cur_val += dval[idx]
            active_bins += dbin[idx]
            active_loci += dlocus[idx]
            idx += 1
        if active_bins == 0:
            cur_val = 0.0
        if idx < m:
            nxt_p = pos[idx]
            if nxt_p > p and active_bins > 0:
                if use_mean:
                    v = cur_val / np.float64(active_loci) if active_loci > 0 else 0.0
                else:
                    v = cur_val
                if abs(v) > 1e-15:
                    if out_n > 0 and ends[out_n - 1] == p and values[out_n - 1] == v:
                        ends[out_n - 1] = nxt_p
                    else:
                        starts[out_n] = p
                        ends[out_n] = nxt_p
                        values[out_n] = v
                        out_n += 1

    return starts[:out_n], ends[:out_n], values[:out_n]


def project_attributions_to_intervals(
    loci_df,
    attributions,
    window_sizes,
    half_n_windows,
    chrom_sizes,
    *,
    aggregate="sum",
    max_window_size=None,
):
    """Project per-locus `(N, 2 * n_per_strand)` Stage-A attributions onto
    strand-specific genomic bigWig intervals `(plus_df, minus_df)`.

    Each bin `(W_z)` contributes per-bp attribution density `phi / W_z` over
    its exact genomic interval (matching `pydreg.features`). Overlapping zooms
    within a locus sum (preserving exact integral completeness
    `sum_p (plus(p) + minus(p)) == sum_n (f(x_n) - f(r))` when all zooms are
    included and within chromosome bounds). Across overlapping loci:
    - `aggregate="sum"`: sums densities across covering loci.
    - `aggregate="mean"`: divides each base's summed density by the number of
      covering loci at that base.
    """
    if aggregate not in EXPLAIN_AGGREGATES:
        raise ValueError(
            f"unknown aggregate {aggregate!r}, expected one of {list(EXPLAIN_AGGREGATES)}"
        )
    window_sizes = np.asarray(window_sizes, dtype=np.int64)
    half_n_windows = np.asarray(half_n_windows, dtype=np.int64)
    n_per_strand = int(2 * np.sum(half_n_windows))
    attributions = np.asarray(attributions, dtype=np.float64)
    if attributions.shape != (len(loci_df), 2 * n_per_strand):
        raise ValueError(
            f"attributions shape {attributions.shape} != "
            f"({len(loci_df)}, {2 * n_per_strand})"
        )

    max_w = 0 if max_window_size is None else int(max_window_size)
    use_mean = aggregate == "mean"

    empty_df = pd.DataFrame(
        {
            "chrom": pd.Series(dtype=object),
            "start": pd.Series(dtype=np.int64),
            "end": pd.Series(dtype=np.int64),
            "value": pd.Series(dtype=np.float64),
        }
    )
    if len(loci_df) == 0:
        return empty_df.copy(), empty_df.copy()

    loci_reset = loci_df.reset_index(drop=True)
    # Emit chromosomes in lexicographical order so bigWig writers don't need
    # a multi-million-row DataFrame sort later.
    chrom_groups = sorted(
        loci_reset.groupby("chrom", sort=False), key=lambda kv: str(kv[0])
    )

    strand_parts = [[], []]
    for chrom, group in chrom_groups:
        chrom_size = chrom_sizes.get(chrom)
        if chrom_size is None or chrom_size <= 0:
            logger.warning(
                "skipping %d loci on chromosome %r absent from bigWig header",
                len(group),
                chrom,
            )
            continue
        row_idx = group.index.to_numpy()
        centers = group["center"].to_numpy(dtype=np.int64)

        for strand_idx, col_slice in (
            (0, slice(0, n_per_strand)),
            (1, slice(n_per_strand, 2 * n_per_strand)),
        ):
            strand_attr = np.ascontiguousarray(attributions[row_idx, col_slice])
            pos, dval, dbin, dlocus = _collect_strand_events_numba(
                centers,
                strand_attr,
                window_sizes,
                half_n_windows,
                int(chrom_size),
                max_w,
                use_mean,
            )
            if pos.shape[0] == 0:
                continue
            order = np.argsort(pos, kind="quicksort")
            starts, ends, vals = _sweep_intervals_numba(
                pos[order],
                dval[order],
                dbin[order],
                dlocus[order],
                use_mean,
            )
            if starts.shape[0] > 0:
                strand_parts[strand_idx].append(
                    pd.DataFrame(
                        {
                            "chrom": np.full(starts.shape[0], chrom, dtype=object),
                            "start": starts,
                            "end": ends,
                            "value": vals,
                        }
                    )
                )

    plus_df = (
        pd.concat(strand_parts[0], ignore_index=True)
        if strand_parts[0]
        else empty_df.copy()
    )
    minus_df = (
        pd.concat(strand_parts[1], ignore_index=True)
        if strand_parts[1]
        else empty_df.copy()
    )
    return plus_df, minus_df


def write_explain_outputs(
    out_prefix,
    chrom_sizes,
    plus_df,
    minus_df,
    *,
    loci_df=None,
    attributions=None,
    scores=None,
    baseline_score=None,
    window_sizes=None,
    half_n_windows=None,
    save_features=False,
    cores=1,
    output_format="bw",
    fw_path=None,
    fw_append=False,
    sample=None,
    track_metadata=None,
    genome=None,
    method=None,
    baseline=None,
    aggregate=None,
):
    """Write strand-specific attribution tracks as bigWigs (`output_format='bw'`),
    a figwig file (`output_format='fw'`), or both (`output_format='both'`),
    plus optional feature `.npz`."""
    io.validate_output_format(output_format)
    written = {}

    if output_format in ("bw", "both"):
        bw_n_jobs = max(1, cores // min(cores, 2)) if cores > 1 else 1
        plus_path = f"{out_prefix}.dREG.attr.plus.bw"
        minus_path = f"{out_prefix}.dREG.attr.minus.bw"

        with ThreadPoolExecutor(max_workers=min(max(1, cores), 2)) as pool:
            f_plus = pool.submit(
                io.write_bigwig,
                plus_path,
                chrom_sizes,
                plus_df,
                value_col="value",
                n_jobs=bw_n_jobs,
            )
            f_minus = pool.submit(
                io.write_bigwig,
                minus_path,
                chrom_sizes,
                minus_df,
                value_col="value",
                n_jobs=bw_n_jobs,
            )
            f_plus.result()
            f_minus.result()
        written["plus_bw"] = plus_path
        written["minus_bw"] = minus_path

    if output_format in ("fw", "both"):
        target_fw = fw_path if fw_path is not None else f"{out_prefix}.dREG.attr.fw"
        base_meta = dict(track_metadata) if track_metadata else {}
        if sample is not None:
            base_meta["sample"] = sample
        if method is not None:
            base_meta["method"] = str(method)
        if isinstance(baseline, str):
            base_meta["baseline"] = baseline
        if aggregate is not None:
            base_meta["aggregate"] = str(aggregate)
        prefix = f"{sample}." if sample is not None else ""
        group_specs = [
            (
                {
                    **base_meta,
                    "name": f"{prefix}attr.+",
                    "dtype": "float32",
                    "kind": "attribution",
                    "strand": "+",
                },
                plus_df,
                "value",
            ),
            (
                {
                    **base_meta,
                    "name": f"{prefix}attr.-",
                    "dtype": "float32",
                    "kind": "attribution",
                    "strand": "-",
                },
                minus_df,
                "value",
            ),
        ]
        file_attrs = {
            "tool": "pydreg",
            "pydreg_version": __version__,
            "missing": "0.0",
        }
        io.write_figwig_tracks(
            target_fw,
            chrom_sizes,
            group_specs,
            attributes=file_attrs,
            genome=genome,
            append=fw_append,
            n_jobs=cores,
        )
        written["attr_fw"] = target_fw

    if save_features:
        npz_path = f"{out_prefix}.dREG.attr.npz"
        np.savez_compressed(
            npz_path,
            chrom=loci_df["chrom"].astype(str).to_numpy(),
            center=loci_df["center"].to_numpy(dtype=np.int64),
            attributions=np.asarray(attributions, dtype=np.float64),
            score=np.asarray(scores, dtype=np.float64),
            baseline_score=np.float64(baseline_score),
            window_sizes=np.asarray(window_sizes, dtype=np.int64),
            half_n_windows=np.asarray(half_n_windows, dtype=np.int64),
        )
        written["features_npz"] = npz_path
    return written


def explain_from_readers(
    bw_plus,
    bw_minus,
    dreg_model,
    loci,
    out_prefix=None,
    *,
    method="ig",
    baseline="zero-signal",
    aggregate="sum",
    max_window_size=None,
    step=None,
    save_features=False,
    backend_name=None,
    float64=False,
    query_chunk=None,
    cupy_sv_chunk=None,
    tf32=False,
    cores=1,
    write_outputs=True,
    output_format="bw",
    fw_path=None,
    fw_append=False,
    sample=None,
    track_metadata=None,
    genome=None,
    progress=False,
    release_host_sv=False,
):
    """Run attribution and genomic projection using already-open bigWig/figwig
    readers and an already-loaded `DREGModel`. Shared by `run_explain`,
    `run_explain_batch`, and `pipeline.run(..., explain_peaks=True)`."""
    io.validate_output_format(output_format)
    loci_df = load_loci(loci, step=step)
    window_sizes = dreg_model.window_sizes.copy()
    half_n_windows = dreg_model.half_n_windows.copy()

    attributions, scores, baseline_score = explain_positions(
        bw_plus,
        bw_minus,
        dreg_model,
        loci_df,
        method=method,
        baseline=baseline,
        backend_name=backend_name,
        float64=float64,
        query_chunk=query_chunk,
        cupy_sv_chunk=cupy_sv_chunk,
        tf32=tf32,
        progress=progress,
        release_host_sv=release_host_sv,
    )

    plus_df, minus_df = project_attributions_to_intervals(
        loci_df,
        attributions,
        window_sizes,
        half_n_windows,
        bw_plus.chrom_sizes,
        aggregate=aggregate,
        max_window_size=max_window_size,
    )

    written = {}
    if write_outputs:
        if out_prefix is None and not (output_format == "fw" and fw_path is not None and not save_features):
            raise ValueError("out_prefix is required when write_outputs=True")
        written = write_explain_outputs(
            out_prefix,
            bw_plus.chrom_sizes,
            plus_df,
            minus_df,
            loci_df=loci_df,
            attributions=attributions,
            scores=scores,
            baseline_score=baseline_score,
            window_sizes=window_sizes,
            half_n_windows=half_n_windows,
            save_features=save_features,
            cores=cores,
            output_format=output_format,
            fw_path=fw_path,
            fw_append=fw_append,
            sample=sample,
            track_metadata=track_metadata,
            genome=genome,
            method=method,
            baseline=baseline,
            aggregate=aggregate,
        )

    return {
        "loci": loci_df,
        "attributions": attributions,
        "scores": scores,
        "baseline_score": baseline_score,
        "plus_intervals": plus_df,
        "minus_intervals": minus_df,
        "outputs": written,
    }


def run_explain(
    plus_bw_path,
    minus_bw_path,
    loci,
    out_prefix,
    *,
    method="ig",
    baseline="zero-signal",
    aggregate="sum",
    max_window_size=None,
    step=None,
    save_features=False,
    backend_name=None,
    float64=False,
    svr_model_path=None,
    query_chunk=None,
    cupy_sv_chunk=None,
    tf32=False,
    cores=1,
    check_input=True,
    write_outputs=True,
    output_format="bw",
    plus_track=None,
    minus_track=None,
    select=None,
    allow_int_index=True,
    progress=False,
):
    """End-to-end driver for `pydreg explain`: opens either a pair of bigWigs
    or a single figwig (`.fw`) file (`minus_bw_path=None`), loads `DREGModel`,
    computes exact Stage-A attributions for `loci` (BED file or DataFrame), and
    writes `{out_prefix}.dREG.attr.plus.bw`/`minus.bw` and/or
    `{out_prefix}.dREG.attr.fw` (plus optional `.npz` when
    `save_features=True`)."""
    io.validate_output_format(output_format)
    validate_explain_options(
        backend_name=backend_name,
        method=method,
        baseline=baseline,
        aggregate=aggregate,
        max_window_size=max_window_size,
    )
    prev_numba_threads = numba.get_num_threads()
    prev_reader_threads = io._N_JOBS
    numba.set_num_threads(cores)
    io.set_reader_threads(cores)
    try:
        with threadpoolctl.threadpool_limits(limits=cores):
            pair = io.open_signal_pair(
                plus_bw_path,
                minus_bw_path,
                plus_track=plus_track,
                minus_track=minus_track,
                select=select,
                allow_int_index=allow_int_index,
            )
            if check_input:
                io.check_signal_pair(pair)

            t0 = time.perf_counter()
            logger.info("loading SVR model...")
            model = (
                DREGModel(svr_model_path)
                if svr_model_path is not None
                else DREGModel.from_pretrained()
            )
            logger.info("loading SVR model done in %.2fs", time.perf_counter() - t0)

            return explain_from_readers(
                pair.plus,
                pair.minus,
                model,
                loci,
                out_prefix=out_prefix,
                method=method,
                baseline=baseline,
                aggregate=aggregate,
                max_window_size=max_window_size,
                step=step,
                save_features=save_features,
                backend_name=backend_name,
                float64=float64,
                query_chunk=query_chunk,
                cupy_sv_chunk=cupy_sv_chunk,
                tf32=tf32,
                cores=cores,
                write_outputs=write_outputs,
                output_format=output_format,
                track_metadata=pair.metadata,
                genome=pair.genome,
                progress=progress,
                release_host_sv=True,
            )
    finally:
        numba.set_num_threads(prev_numba_threads)
        io.set_reader_threads(prev_reader_threads)


def run_explain_batch(
    fw_path,
    loci,
    out_dir,
    *,
    select=None,
    group_by=None,
    method="ig",
    baseline="zero-signal",
    aggregate="sum",
    max_window_size=None,
    step=None,
    save_features=False,
    backend_name=None,
    float64=False,
    svr_model_path=None,
    query_chunk=None,
    cupy_sv_chunk=None,
    tf32=False,
    cores=1,
    check_input=True,
    write_outputs=True,
    output_format="bw",
    progress=False,
):
    """Run exact feature attribution for `loci` across every paired sample in
    a multi-sample figwig (`.fw`) file, loading `DREGModel` once.

    With `output_format='fw'` (or `'both'`), appends every sample's
    `{sample}.attr.+` and `{sample}.attr.-` tracks into one combined
    `{out_dir}/dREG.attr.fw`. Returns `{sample_name: explain_result}`."""
    io.validate_output_format(output_format)
    validate_explain_options(
        backend_name=backend_name,
        method=method,
        baseline=baseline,
        aggregate=aggregate,
        max_window_size=max_window_size,
    )
    prev_numba_threads = numba.get_num_threads()
    prev_reader_threads = io._N_JOBS
    numba.set_num_threads(cores)
    io.set_reader_threads(cores)
    try:
        with threadpoolctl.threadpool_limits(limits=cores):
            pairs = io.resolve_figwig_pairs(
                fw_path, select=select, group_by=group_by
            )
            logger.info(
                "resolved %d sample pair(s) from %s: %s",
                len(pairs),
                fw_path,
                ", ".join(p.sample for p in pairs),
            )
            if check_input:
                for pair in pairs:
                    io.check_signal_pair(pair)

            loci_df = load_loci(loci, step=step)

            if write_outputs:
                os.makedirs(out_dir, exist_ok=True)

            t0 = time.perf_counter()
            logger.info("loading SVR model...")
            model = (
                DREGModel(svr_model_path)
                if svr_model_path is not None
                else DREGModel.from_pretrained()
            )
            logger.info("loading SVR model done in %.2fs", time.perf_counter() - t0)

            combined_attr_fw = os.path.join(out_dir, "dREG.attr.fw")
            results = {}
            for idx, pair in enumerate(pairs):
                sample_prefix = os.path.join(out_dir, pair.sample)
                results[pair.sample] = explain_from_readers(
                    pair.plus,
                    pair.minus,
                    model,
                    loci_df,
                    out_prefix=sample_prefix,
                    method=method,
                    baseline=baseline,
                    aggregate=aggregate,
                    max_window_size=max_window_size,
                    step=None,  # already tiled into loci_df
                    save_features=save_features,
                    backend_name=backend_name,
                    float64=float64,
                    query_chunk=query_chunk,
                    cupy_sv_chunk=cupy_sv_chunk,
                    tf32=tf32,
                    cores=cores,
                    write_outputs=write_outputs,
                    output_format=output_format,
                    fw_path=combined_attr_fw,
                    fw_append=(idx > 0),
                    sample=pair.sample,
                    track_metadata=pair.metadata,
                    genome=pair.genome,
                    progress=progress,
                    release_host_sv=(idx == len(pairs) - 1),
                )
            return results
    finally:
        numba.set_num_threads(prev_numba_threads)
        io.set_reader_threads(prev_reader_threads)
