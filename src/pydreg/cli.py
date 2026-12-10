"""Thin CLI entry point mirroring run_dREG.bsh's argument shape (plus/minus
bigWig, output prefix), plus flags for the things this port added: backend
selection and pv/smoothing overrides."""

import argparse
import logging

# Mirrors stats.PMV_LAPLACE_FAST_TAIL_TOL so `pydreg --help` doesn't have to
# import scipy/numba/pandas just to format the help text. Tested for exact
# equality with stats.PMV_LAPLACE_FAST_TAIL_TOL in tests/test_cli.py.
_DEFAULT_PMV_LAPLACE_TAIL_TOL = 1e-6


def __getattr__(name):
    """Lazily expose `pipeline` and `stats` on the module so `pydreg --help`
    stays fast (~20 ms vs ~1 s) while preserving attribute access such as
    `monkeypatch.setattr(cli.pipeline, ...)`."""
    if name == "pipeline":
        from . import pipeline

        globals()["pipeline"] = pipeline
        return pipeline
    if name == "stats":
        from . import stats

        globals()["stats"] = stats
        return stats
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pydreg", description="dREG peak calling")
    parser.add_argument("plus_bw", help="PRO-seq/GRO-seq plus-strand bigWig")
    parser.add_argument("minus_bw", help="PRO-seq/GRO-seq minus-strand bigWig")
    parser.add_argument("out_prefix", help="output file prefix")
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
        help="skip dREG's input check, which samples both bigWigs and stops "
        "if either holds non-integer (normalized) values, mixes positive "
        "and negative values, or looks region-mapped rather than "
        "3'-point-mapped",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="disable tqdm progress bars (shown by default on a terminal; "
        "auto-hidden anyway when stdout is redirected, e.g. to a log file)",
    )
    args = parser.parse_args(argv)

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
    pipeline_mod.run(
        args.plus_bw,
        args.minus_bw,
        args.out_prefix,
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
        progress=not args.no_progress,
    )


if __name__ == "__main__":
    main()
