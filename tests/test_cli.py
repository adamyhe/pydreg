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

    # Importing pydreg.cli and running --help in a clean interpreter must not
    # pull in heavy runtime dependencies (scipy, numba, pandas).
    code = (
        "import sys, pydreg.cli\n"
        "try:\n"
        "    pydreg.cli.main(['--help'])\n"
        "except SystemExit:\n"
        "    pass\n"
        "loaded = [m for m in ('scipy', 'numba', 'pandas') if m in sys.modules]\n"
        "assert not loaded, f'unexpected eager imports: {loaded}'\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True)
