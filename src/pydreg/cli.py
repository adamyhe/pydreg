"""Thin CLI entry point mirroring run_dREG.bsh's argument shape (plus/minus
bigWig, output prefix), plus single-file figwig (`.fw`/`.figwig`) auto-
detection, track selection/batching, and flags for the things this port added:
backend selection, output format, and pv/smoothing overrides."""

import argparse
import logging
import os
import sys

# Mirrors stats.PMV_LAPLACE_FAST_TAIL_TOL so `pydreg --help` doesn't have to
# import scipy/numba/pandas just to format the help text. Tested for exact
# equality with stats.PMV_LAPLACE_FAST_TAIL_TOL in tests/test_cli.py.
_DEFAULT_PMV_LAPLACE_TAIL_TOL = 1e-6

_FIGWIG_MAGIC = b"FIGW"
_FIGWIG_EXTENSIONS = (".fw", ".figwig")


def __getattr__(name):
    """Lazily expose `pipeline`, `stats`, and `explain` on the module so
    `pydreg --help` stays fast (~20 ms vs ~1 s) while preserving attribute
    access such as `monkeypatch.setattr(cli.pipeline, ...)`."""
    if name == "pipeline":
        from . import pipeline

        globals()["pipeline"] = pipeline
        return pipeline
    if name == "stats":
        from . import stats

        globals()["stats"] = stats
        return stats
    if name == "explain":
        from . import explain

        globals()["explain"] = explain
        return explain
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _is_figwig_cli_arg(path):
    """Stdlib-only check matching `io.is_figwig_path` (4-byte `FIGW` magic if
    the file exists on disk, else `.fw`/`.figwig` suffix case-insensitively)."""
    if os.path.isfile(path):
        try:
            with open(path, "rb") as fh:
                return fh.read(4) == _FIGWIG_MAGIC
        except OSError:
            return False
    return path.lower().endswith(_FIGWIG_EXTENSIONS)


def _add_figwig_and_output_args(parser):
    parser.add_argument(
        "--plus-track",
        default=None,
        help="plus-strand track name inside a figwig (.fw/.figwig) input "
        "(must be paired with --minus-track; cannot be combined with "
        "--select, --all-samples, or --group-by)",
    )
    parser.add_argument(
        "--minus-track",
        default=None,
        help="minus-strand track name inside a figwig (.fw/.figwig) input "
        "(must be paired with --plus-track)",
    )
    parser.add_argument(
        "--select",
        action="extend",
        nargs="+",
        default=None,
        metavar="KEY=VALUE",
        help="filter tracks inside a figwig (.fw/.figwig) input by metadata "
        "attributes (e.g. --select sample=K562 assay=PRO-seq)",
    )
    parser.add_argument(
        "--all-samples",
        action="store_true",
        help="batch mode: run across every paired sample in a multi-sample "
        "figwig (.fw/.figwig) file, treating out_prefix as an output directory",
    )
    parser.add_argument(
        "--group-by",
        action="extend",
        nargs="+",
        default=None,
        metavar="KEY",
        help="batch mode: group figwig (.fw/.figwig) tracks into sample pairs "
        "by one or more metadata keys (e.g. --group-by biosample replicate), "
        "treating out_prefix as an output directory",
    )
    parser.add_argument(
        "--output-format",
        choices=["bw", "fw", "both"],
        default="bw",
        help="output format for continuous signal tracks: 'bw' (default, "
        "bigWig files), 'fw' (figwig .fw file; combined across samples in "
        "batch mode), or 'both'. BED/tabix outputs are always written",
    )


def _validate_figwig_flags(parser, args, *, is_figwig_mode):
    batch_mode = bool(args.all_samples or args.group_by is not None)
    has_explicit_tracks = args.plus_track is not None or args.minus_track is not None

    if not is_figwig_mode:
        if has_explicit_tracks or args.select is not None or batch_mode:
            parser.error(
                "--plus-track, --minus-track, --select, --all-samples, and "
                "--group-by are only valid with a single figwig (.fw/.figwig) input"
            )
        return False

    if (args.plus_track is None) != (args.minus_track is None):
        parser.error("--plus-track and --minus-track must be provided together")
    if batch_mode and has_explicit_tracks:
        parser.error(
            "cannot combine --plus-track/--minus-track with "
            "--all-samples/--group-by"
        )
    if args.select is not None and has_explicit_tracks:
        parser.error("cannot combine --select with --plus-track/--minus-track")
    return batch_mode


def _explain_main(argv=None):
    parser = argparse.ArgumentParser(
        prog="pydreg explain",
        usage=(
            "%(prog)s [options] plus.bw minus.bw loci.bed out_prefix\n"
            "       %(prog)s [options] input.fw loci.bed out_prefix"
        ),
        description="Exact feature attribution and attribution tracks for dREG loci",
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        metavar="INPUT",
        help="either <plus_bw> <minus_bw> <loci_bed> <out_prefix> for bigWig "
        "input, or <input.fw> <loci_bed> <out_prefix> for figwig (.fw/.figwig) "
        "input (loci_bed auto-uses column 6 center for *.dREG.peak.full.bed.gz, "
        "else midpoint)",
    )
    _add_figwig_and_output_args(parser)
    parser.add_argument(
        "--method",
        choices=["ig", "deeplift"],
        default="ig",
        help="attribution method in Stage-A feature space (default: ig)",
    )
    parser.add_argument(
        "--baseline",
        choices=["zero-signal", "mean"],
        default="zero-signal",
        help="attribution baseline: 'zero-signal' (0.01 everywhere, exact "
        "silent-genome Stage-A vector) or 'mean' (support-vector mean)",
    )
    parser.add_argument(
        "--aggregate",
        choices=["sum", "mean"],
        default="sum",
        help="how to combine overlapping loci when projecting to tracks "
        "(default: sum, preserving exact global completeness)",
    )
    parser.add_argument(
        "--max-window-size",
        type=int,
        default=None,
        help="optional maximum zoom bin width (bp) to include in projected "
        "tracks; omitted includes all zooms for exact completeness",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=None,
        help="optional bp stride to tile query centers across BED intervals; "
        "omitted explains one center per BED row",
    )
    parser.add_argument(
        "--save-features",
        action="store_true",
        help="also save per-locus (N, 360) Stage-A attributions to "
        "{out_prefix}.dREG.attr.npz (by default only signal tracks are written)",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "cupy", "cpu", "numpy"],
        default="auto",
        help="attribution backend; 'auto' uses cupy when CUDA is available, "
        "otherwise parallel Numba cpu",
    )
    parser.add_argument(
        "--float64",
        action="store_true",
        help="use full float64 precision on the cupy GPU backend instead of "
        "mixed float32/float64 (CPU always runs in float64)",
    )
    parser.add_argument(
        "--tf32",
        action="store_true",
        help="enable TF32 matmuls on the cupy GPU backend (off by default)",
    )
    parser.add_argument(
        "--svr-model",
        default=None,
        help="local SVR scorer model file (.safetensors or .safetensors.zst); "
        "omitted uses the pretrained Hugging Face weight",
    )
    parser.add_argument(
        "--query-chunk",
        type=int,
        default=None,
        help="loci explained per batch (default: 1024)",
    )
    parser.add_argument(
        "--cupy-sv-chunk",
        type=int,
        default=None,
        help="support vectors per CuPy GPU chunk (default: 16384)",
    )
    parser.add_argument(
        "-p",
        "--cores",
        type=int,
        default=1,
        help="CPU cores for numba, BLAS, and bigWig/figwig I/O",
    )
    parser.add_argument(
        "--skip-input-check",
        action="store_true",
        help="skip dREG's bigWig/figwig input check",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="disable tqdm progress bars",
    )
    args = parser.parse_args(argv)

    if len(args.inputs) == 4:
        plus_bw, minus_bw, loci_bed, out_prefix = args.inputs
        is_figwig_mode = False
    elif len(args.inputs) == 3:
        plus_bw, loci_bed, out_prefix = args.inputs
        minus_bw = None
        if not _is_figwig_cli_arg(plus_bw):
            parser.error(
                f"{plus_bw!r} is not a figwig (.fw/.figwig) file; bigWig input "
                f"requires 4 positional arguments: "
                f"<plus_bw> <minus_bw> <loci_bed> <out_prefix>"
            )
        is_figwig_mode = True
    else:
        parser.error(
            "expected either 4 positional arguments "
            "(<plus_bw> <minus_bw> <loci_bed> <out_prefix>) or 3 for figwig "
            "input (<input.fw> <loci_bed> <out_prefix>)"
        )

    batch_mode = _validate_figwig_flags(parser, args, is_figwig_mode=is_figwig_mode)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    explain_mod = globals().get("explain")
    if explain_mod is None:
        explain_mod = __getattr__("explain")

    backend_name = None if args.backend == "auto" else args.backend
    if batch_mode:
        return explain_mod.run_explain_batch(
            plus_bw,
            loci_bed,
            out_prefix,
            select=args.select,
            group_by=args.group_by,
            method=args.method,
            baseline=args.baseline,
            aggregate=args.aggregate,
            max_window_size=args.max_window_size,
            step=args.step,
            save_features=args.save_features,
            backend_name=backend_name,
            float64=args.float64,
            svr_model_path=args.svr_model,
            query_chunk=args.query_chunk,
            cupy_sv_chunk=args.cupy_sv_chunk,
            tf32=args.tf32,
            cores=args.cores,
            check_input=not args.skip_input_check,
            output_format=args.output_format,
            progress=not args.no_progress,
        )

    extra_kwargs = (
        {
            "plus_track": args.plus_track,
            "minus_track": args.minus_track,
            "select": args.select,
            "allow_int_index": False,
        }
        if is_figwig_mode
        else {}
    )
    explain_mod.run_explain(
        plus_bw,
        minus_bw,
        loci_bed,
        out_prefix,
        method=args.method,
        baseline=args.baseline,
        aggregate=args.aggregate,
        max_window_size=args.max_window_size,
        step=args.step,
        save_features=args.save_features,
        backend_name=backend_name,
        float64=args.float64,
        svr_model_path=args.svr_model,
        query_chunk=args.query_chunk,
        cupy_sv_chunk=args.cupy_sv_chunk,
        tf32=args.tf32,
        cores=args.cores,
        check_input=not args.skip_input_check,
        output_format=args.output_format,
        progress=not args.no_progress,
        **extra_kwargs,
    )


def main(argv=None):
    raw_argv = sys.argv[1:] if argv is None else list(argv)
    if raw_argv and raw_argv[0] == "explain" and not os.path.isfile(raw_argv[0]):
        return _explain_main(raw_argv[1:])

    parser = argparse.ArgumentParser(
        prog="pydreg",
        usage=(
            "%(prog)s [options] plus.bw minus.bw out_prefix\n"
            "       %(prog)s [options] input.fw out_prefix"
        ),
        description="dREG peak calling",
        epilog="Run 'pydreg explain --help' for feature attribution of peaks or genomic loci.",
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        metavar="INPUT",
        help="either <plus_bw> <minus_bw> <out_prefix> for bigWig input, or "
        "<input.fw> <out_prefix> for figwig (.fw/.figwig) input",
    )
    _add_figwig_and_output_args(parser)
    parser.add_argument(
        "--backend",
        choices=["auto", "cupy", "mlx", "sklearn", "numpy"],
        default="auto",
        help="scoring backend; 'auto' uses cupy when CuPy sees a usable CUDA "
        "device, mlx when MLX sees a usable Apple Silicon GPU, otherwise "
        "numpy. An explicit choice raises if that backend isn't usable, "
        "rather than silently falling back.",
    )
    parser.add_argument(
        "--svr-model",
        default=None,
        help="local SVR scorer model file (.safetensors or .safetensors.zst); "
        "omitted uses the pretrained Hugging Face weight",
    )
    parser.add_argument(
        "--rf-model",
        default=None,
        help="local random-forest peak-splitter model file (.safetensors or "
        ".safetensors.zst); omitted uses the pretrained Hugging Face weight",
    )
    parser.add_argument("--smoothwidth", type=int, default=4)
    parser.add_argument("--pv-adjust", default="fdr")
    parser.add_argument("--pv-threshold", type=float, default=0.05)
    parser.add_argument(
        "--query-chunk",
        type=int,
        default=None,
        help="positions scored per batch; defaults to a backend-specific size "
        "(see pydreg.backend.DEFAULT_QUERY_CHUNK)",
    )
    parser.add_argument(
        "--cupy-sv-chunk",
        type=int,
        default=None,
        help="support vectors (of 605,187) evaluated per GPU kernel/GEMM call "
        "for the cupy backend specifically; defaults to "
        "_build_cupy_predict_fn's own default. The main lever for trading GPU "
        "memory for fewer, larger (better-amortized) kernel launches -- real "
        "headroom varies by card, so this is left tunable rather than hardcoded",
    )
    parser.add_argument(
        "--mlx-sv-chunk",
        type=int,
        default=None,
        help="the same lever as --cupy-sv-chunk, but for the mlx backend "
        "specifically; defaults to _build_mlx_predict_fn's own default",
    )
    parser.add_argument(
        "--tf32",
        action="store_true",
        help="let the GPU backends (cupy, mlx) run their main matrix multiply "
        "at TF32 precision on hardware that has it (NVIDIA compute capability "
        "8.0+, Apple M5). Faster end to end (~1.48x on an A100, ~1.25x on an "
        "L40S, ~1.57x on an M5), but peaks agree less closely with real dREG "
        "(Jaccard ~0.996 vs ~0.9998 on Jurkat ChRO-seq) and results then "
        "depend on the GPU model. Off by default; ignored on CPU backends",
    )
    parser.add_argument(
        "-p",
        "--cores",
        type=int,
        default=1,
        help="cores pydreg is allowed to use, applied consistently across "
        "the pipeline: worker processes for the final CPU peak-calling "
        "stage (legacy dREG parallelized this stage in 500-peak blocks), "
        "and numba's thread count for the parallelized feature-extraction/"
        "informative-position-scanning kernels -- one number instead of "
        "two independently-tunable ones, so the pipeline can't end up "
        "restricted in one stage and unrestricted in another. Set this to "
        "the max number of cores you can spare -- the default of 1 is just "
        "a safe, non-surprising starting point, not a recommendation",
    )
    parser.add_argument(
        "--peak-calling-block-width",
        type=int,
        default=100,
        help="candidate broad peaks per peak-calling worker task; smaller "
        "blocks improve load balancing on uneven broad peaks",
    )
    parser.add_argument(
        "--pmv-laplace-cdf-maxpts",
        type=int,
        default=25000,
        help="maximum integration points for each SciPy multivariate-normal "
        "CDF inside pmv_laplace; 25000 matches R's mvtnorm::pmvnorm()/"
        "GenzBretz() default. Lower values trade fidelity for further speed; "
        "higher values exceed what R's own reference implementation ever computed",
    )
    parser.add_argument(
        "--pmv-laplace-cdf-eps",
        type=float,
        default=1e-3,
        help="absolute/relative tolerance for each SciPy multivariate-normal "
        "CDF inside pmv_laplace; 1e-3 matches R's mvtnorm::pmvnorm()/"
        "GenzBretz() default. Lower values increase precision beyond R's own "
        "reference implementation, at a large speed cost",
    )
    parser.add_argument(
        "--pmv-laplace-tail-tol",
        type=float,
        default=None,
        help="stop pmv_laplace's z-grid integration loop once the "
        f"remaining tail's provable upper bound falls below this "
        f"tolerance, instead of evaluating the full grid. Defaults (with "
        f"this flag omitted) to {_DEFAULT_PMV_LAPLACE_TAIL_TOL:g} -- a "
        "validated fast-but-approximate mode; see docs/OPTIMIZATION.md for "
        "the measured speed/fidelity numbers behind this value. Pass 0.0 "
        "for exact -- identical to R. Unlike --pmv-laplace-cdf-maxpts/-eps "
        "(which only change how precisely a fixed integral is evaluated), "
        "this changes how much of the integral is evaluated at all, "
        "bounded by this tolerance regardless of the actual peak's "
        "cor_mat/x -- see stats.set_pmv_laplace_tail_tol's docstring. "
        "Overrides --pmv-laplace-exact if both are given",
    )
    parser.add_argument(
        "--pmv-laplace-exact",
        action="store_true",
        help="use exact z-grid integration (identical to R) instead of "
        "the default fast-but-approximate tail-truncated mode -- slower; "
        "pass --pmv-laplace-tail-tol explicitly to use some other "
        "tolerance instead",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="seed the randomized QMC integration inside pmv_laplace, the "
        "only stochastic step in the pipeline, making the called peaks "
        "reproducible run-to-run (and independent of --cores). Omitted by "
        "default: each p-value draws fresh OS entropy, as it always has. "
        "Reproducibility holds for a fixed environment and a fixed set of "
        "--pmv-laplace-* settings, not across platforms or SciPy versions. "
        "Two runs at different seeds, diffed, measure how much of the "
        "called-peak set is FDR-boundary noise",
    )
    parser.add_argument(
        "--skip-input-check",
        action="store_true",
        help="skip dREG's input check, which samples both strands and stops "
        "if either holds non-integer (normalized) values, mixes positive "
        "and negative values, has negative plus-strand counts, or looks "
        "region-mapped rather than 3'-point-mapped",
    )
    parser.add_argument(
        "--explain-peaks",
        action="store_true",
        help="after peak calling, compute exact feature attributions for all "
        "called significant peaks (requires `pydreg[explain]`) and write "
        "{out_prefix}.dREG.attr.plus.bw / minus.bw (or .dREG.attr.fw according "
        "to --output-format)",
    )
    parser.add_argument(
        "--explain-method",
        choices=["ig", "deeplift"],
        default="ig",
        help="attribution method when --explain-peaks is set (default: ig)",
    )
    parser.add_argument(
        "--explain-baseline",
        choices=["zero-signal", "mean"],
        default="zero-signal",
        help="attribution baseline when --explain-peaks is set (default: zero-signal)",
    )
    parser.add_argument(
        "--explain-aggregate",
        choices=["sum", "mean"],
        default="sum",
        help="overlap aggregation for attribution tracks when --explain-peaks "
        "is set (default: sum)",
    )
    parser.add_argument(
        "--explain-max-window-size",
        type=int,
        default=None,
        help="optional maximum zoom bin width (bp) for attribution tracks "
        "when --explain-peaks is set",
    )
    parser.add_argument(
        "--explain-save-features",
        action="store_true",
        help="also save per-peak (N, 360) Stage-A attributions to "
        "{out_prefix}.dREG.attr.npz when --explain-peaks is set",
    )
    parser.add_argument(
        "--explain-backend",
        choices=["auto", "cupy", "cpu", "numpy"],
        default=None,
        help="override backend for --explain-peaks (defaults to --backend; "
        "use --explain-backend cpu if running peak calling with --backend mlx)",
    )
    parser.add_argument(
        "--explain-float64",
        action="store_true",
        help="use full float64 precision on CuPy GPU for --explain-peaks",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="disable tqdm progress bars (shown by default on a terminal; "
        "auto-hidden anyway when stdout is redirected, e.g. to a log file)",
    )
    args = parser.parse_args(argv)

    if len(args.inputs) == 3:
        plus_bw, minus_bw, out_prefix = args.inputs
        is_figwig_mode = False
    elif len(args.inputs) == 2:
        plus_bw, out_prefix = args.inputs
        minus_bw = None
        if not _is_figwig_cli_arg(plus_bw):
            parser.error(
                f"{plus_bw!r} is not a figwig (.fw/.figwig) file; bigWig input "
                f"requires 3 positional arguments: <plus_bw> <minus_bw> <out_prefix>"
            )
        is_figwig_mode = True
    else:
        parser.error(
            "expected either 3 positional arguments (<plus_bw> <minus_bw> <out_prefix>) "
            "or 2 for figwig input (<input.fw> <out_prefix>)"
        )

    batch_mode = _validate_figwig_flags(parser, args, is_figwig_mode=is_figwig_mode)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    if args.pmv_laplace_tail_tol is not None:
        pmv_laplace_tail_tol = args.pmv_laplace_tail_tol
    elif args.pmv_laplace_exact:
        pmv_laplace_tail_tol = 0.0
    else:
        pmv_laplace_tail_tol = _DEFAULT_PMV_LAPLACE_TAIL_TOL

    pipeline_mod = globals().get("pipeline")
    if pipeline_mod is None:
        pipeline_mod = __getattr__("pipeline")

    backend_name = None if args.backend == "auto" else args.backend
    explain_backend = args.explain_backend

    if batch_mode:
        return pipeline_mod.run_batch(
            plus_bw,
            out_prefix,
            select=args.select,
            group_by=args.group_by,
            backend_name=backend_name,
            svr_model_path=args.svr_model,
            rf_model_path=args.rf_model,
            smoothwidth=args.smoothwidth,
            pv_adjust=args.pv_adjust,
            pv_threshold=args.pv_threshold,
            query_chunk=args.query_chunk,
            cupy_sv_chunk=args.cupy_sv_chunk,
            mlx_sv_chunk=args.mlx_sv_chunk,
            tf32=args.tf32,
            cores=args.cores,
            peak_calling_block_width=args.peak_calling_block_width,
            pmv_laplace_cdf_maxpts=args.pmv_laplace_cdf_maxpts,
            pmv_laplace_cdf_eps=args.pmv_laplace_cdf_eps,
            pmv_laplace_tail_tol=pmv_laplace_tail_tol,
            seed=args.seed,
            check_input=not args.skip_input_check,
            output_format=args.output_format,
            progress=not args.no_progress,
            explain_peaks=args.explain_peaks,
            explain_method=args.explain_method,
            explain_baseline=args.explain_baseline,
            explain_aggregate=args.explain_aggregate,
            explain_max_window_size=args.explain_max_window_size,
            explain_save_features=args.explain_save_features,
            explain_backend=explain_backend,
            explain_float64=args.explain_float64,
        )

    extra_kwargs = (
        {
            "plus_track": args.plus_track,
            "minus_track": args.minus_track,
            "select": args.select,
            "allow_int_index": False,
        }
        if is_figwig_mode
        else {}
    )
    pipeline_mod.run(
        plus_bw,
        minus_bw,
        out_prefix,
        backend_name=backend_name,
        svr_model_path=args.svr_model,
        rf_model_path=args.rf_model,
        smoothwidth=args.smoothwidth,
        pv_adjust=args.pv_adjust,
        pv_threshold=args.pv_threshold,
        query_chunk=args.query_chunk,
        cupy_sv_chunk=args.cupy_sv_chunk,
        mlx_sv_chunk=args.mlx_sv_chunk,
        tf32=args.tf32,
        cores=args.cores,
        peak_calling_block_width=args.peak_calling_block_width,
        pmv_laplace_cdf_maxpts=args.pmv_laplace_cdf_maxpts,
        pmv_laplace_cdf_eps=args.pmv_laplace_cdf_eps,
        pmv_laplace_tail_tol=pmv_laplace_tail_tol,
        seed=args.seed,
        check_input=not args.skip_input_check,
        output_format=args.output_format,
        progress=not args.no_progress,
        explain_peaks=args.explain_peaks,
        explain_method=args.explain_method,
        explain_baseline=args.explain_baseline,
        explain_aggregate=args.explain_aggregate,
        explain_max_window_size=args.explain_max_window_size,
        explain_save_features=args.explain_save_features,
        explain_backend=explain_backend,
        explain_float64=args.explain_float64,
        **extra_kwargs,
    )


if __name__ == "__main__":
    main()
