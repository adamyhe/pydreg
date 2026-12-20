from pydreg import cli, stats


def _run_and_capture(monkeypatch, argv):
    calls = []
    monkeypatch.setattr(
        cli.pipeline, "run", lambda *args, **kwargs: calls.append(kwargs)
    )
    cli.main(argv)
    return calls[0]


def test_pmv_laplace_tail_tol_defaults_to_fast(monkeypatch):
    kwargs = _run_and_capture(monkeypatch, ["plus.bw", "minus.bw", "out"])
    assert kwargs["pmv_laplace_tail_tol"] == stats.PMV_LAPLACE_FAST_TAIL_TOL


def test_pmv_laplace_exact_sets_zero_tail_tol(monkeypatch):
    kwargs = _run_and_capture(
        monkeypatch, ["plus.bw", "minus.bw", "out", "--pmv-laplace-exact"]
    )
    assert kwargs["pmv_laplace_tail_tol"] == 0.0


def test_explicit_pmv_laplace_tail_tol_overrides_exact_flag(monkeypatch):
    kwargs = _run_and_capture(
        monkeypatch,
        [
            "plus.bw",
            "minus.bw",
            "out",
            "--pmv-laplace-exact",
            "--pmv-laplace-tail-tol",
            "1e-3",
        ],
    )
    assert kwargs["pmv_laplace_tail_tol"] == 1e-3


def test_explicit_pmv_laplace_tail_tol_without_exact_flag(monkeypatch):
    kwargs = _run_and_capture(
        monkeypatch,
        ["plus.bw", "minus.bw", "out", "--pmv-laplace-tail-tol", "2e-5"],
    )
    assert kwargs["pmv_laplace_tail_tol"] == 2e-5


def test_seed_defaults_to_none(monkeypatch):
    # Unseeded by default: keeps the long-validated behavior, and keeps a
    # single run from looking more exact than it is.
    kwargs = _run_and_capture(monkeypatch, ["plus.bw", "minus.bw", "out"])
    assert kwargs["seed"] is None


def test_seed_is_passed_through(monkeypatch):
    kwargs = _run_and_capture(
        monkeypatch, ["plus.bw", "minus.bw", "out", "--seed", "20260917"]
    )
    assert kwargs["seed"] == 20260917


def test_tf32_defaults_off(monkeypatch):
    kwargs = _run_and_capture(monkeypatch, ["plus.bw", "minus.bw", "out"])
    assert kwargs["tf32"] is False


def test_tf32_flag_is_passed_through(monkeypatch):
    kwargs = _run_and_capture(monkeypatch, ["plus.bw", "minus.bw", "out", "--tf32"])
    assert kwargs["tf32"] is True


def test_input_check_on_by_default(monkeypatch):
    kwargs = _run_and_capture(monkeypatch, ["plus.bw", "minus.bw", "out"])
    assert kwargs["check_input"] is True


def test_skip_input_check_flag(monkeypatch):
    kwargs = _run_and_capture(
        monkeypatch, ["plus.bw", "minus.bw", "out", "--skip-input-check"]
    )
    assert kwargs["check_input"] is False


def test_cli_lazy_import_matches_stats_default_and_skips_heavy_imports():
    import subprocess
    import sys

    assert cli._DEFAULT_PMV_LAPLACE_TAIL_TOL == stats.PMV_LAPLACE_FAST_TAIL_TOL

    # Importing pydreg.cli and running --help (or explain --help) in a clean
    # interpreter must not pull in heavy runtime dependencies.
    for argv in (["--help"], ["explain", "--help"]):
        code = (
            "import sys, pydreg.cli\n"
            "try:\n"
            f"    pydreg.cli.main({argv!r})\n"
            "except SystemExit:\n"
            "    pass\n"
            "loaded = [m for m in ('scipy', 'numba', 'pandas', 'kernelexplain') if m in sys.modules]\n"
            "assert not loaded, f'unexpected eager imports: {loaded}'\n"
        )
        subprocess.run([sys.executable, "-c", code], check=True, capture_output=True)


def test_explain_subcommand_routes_to_run_explain(monkeypatch):
    calls = []
    monkeypatch.setattr(
        cli.explain, "run_explain", lambda *args, **kwargs: calls.append((args, kwargs))
    )
    cli.main(
        [
            "explain",
            "plus.bw",
            "minus.bw",
            "peaks.bed.gz",
            "out_prefix",
            "--method",
            "deeplift",
            "--baseline",
            "mean",
            "--aggregate",
            "mean",
            "--max-window-size",
            "500",
            "--step",
            "50",
            "--save-features",
            "--backend",
            "cpu",
            "--float64",
            "-p",
            "4",
        ]
    )
    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args == ("plus.bw", "minus.bw", "peaks.bed.gz", "out_prefix")
    assert kwargs["method"] == "deeplift"
    assert kwargs["baseline"] == "mean"
    assert kwargs["aggregate"] == "mean"
    assert kwargs["max_window_size"] == 500
    assert kwargs["step"] == 50
    assert kwargs["save_features"] is True
    assert kwargs["backend_name"] == "cpu"
    assert kwargs["float64"] is True
    assert kwargs["cores"] == 4


def test_explain_peaks_flags_pass_through(monkeypatch):
    kwargs = _run_and_capture(
        monkeypatch,
        [
            "plus.bw",
            "minus.bw",
            "out",
            "--backend",
            "mlx",
            "--explain-peaks",
            "--explain-backend",
            "auto",
            "--explain-method",
            "deeplift",
            "--explain-save-features",
        ],
    )
    assert kwargs["backend_name"] == "mlx"
    assert kwargs["explain_peaks"] is True
    assert kwargs["explain_backend"] == "auto"
    assert kwargs["explain_method"] == "deeplift"
    assert kwargs["explain_save_features"] is True
