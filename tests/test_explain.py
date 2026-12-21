"""Tests for pydreg.explain: DREGModel -> KernelModel parity, Stage-A IG/DeepLIFT
exactness, Numba sweep-line bigWig projection, BED/peak loading, pipeline
--explain-peaks integration, and CPU vs. CuPy GPU parity."""

import json
import sys
import types

from figwig import BigWigReader
import numpy as np
import pandas as pd
import pytest
from safetensors.numpy import save_file

from pydreg import backend, explain, features, io, pipeline
from pydreg.models import DREGModel


def _make_synthetic_dreg_model(tmp_path, *, n_sv=40, seed=7):
    """Build and persist a small realistic DREGModel (.safetensors) with
    nested multi-scale zooms for fast exactness & integration tests."""
    rng = np.random.default_rng(seed)
    window_sizes = np.array([10, 50, 200], dtype=int)
    half_n_windows = np.array([3, 2, 2], dtype=int)
    n_features = 2 * int(2 * np.sum(half_n_windows))  # 28

    sv = rng.normal(0.0, 0.8, size=(n_sv, n_features)).astype(np.float64)
    coefs = rng.normal(0.0, 0.4, size=(n_sv,)).astype(np.float64)
    x_center = rng.uniform(0.1, 0.5, size=(n_features,)).astype(np.float64)
    x_scale = rng.uniform(0.2, 0.6, size=(n_features,)).astype(np.float64)

    path = tmp_path / "toy_svr.safetensors"
    meta = {
        "n_sv": str(n_sv),
        "n_features": str(n_features),
        "gamma": "0.08",
        "rho": "0.15",
        "y_center": "0.35",
        "y_scale": "0.42",
        "gdm_window_sizes": json.dumps(window_sizes.tolist()),
        "gdm_half_nWindows": json.dumps(half_n_windows.tolist()),
    }
    save_file(
        {
            "support_vectors": sv,
            "dual_coef": coefs,
            "x_center": x_center,
            "x_scale": x_scale,
        },
        str(path),
        metadata=meta,
    )
    return DREGModel(str(path)), str(path)


def _numerical_rbf_ig(dreg_model, x, r, n_gl=64):
    """Independent Gauss-Legendre numerical Integrated Gradients on
    DREGModel's Stage-A -> Stage-B RBF formula."""
    nodes, weights = np.polynomial.legendre.leggauss(n_gl)
    ts = 0.5 * (nodes + 1.0)
    ws = 0.5 * weights

    delta = x - r
    grad_avg = np.zeros_like(x, dtype=np.float64)
    sv = dreg_model.SV
    coefs = dreg_model.coefs
    gamma = dreg_model.gamma
    x_center = dreg_model.x_center
    x_scale = dreg_model.x_scale
    y_scale = dreg_model.y_scale

    for t, w in zip(ts, ws):
        xt = r + t * delta
        zt = (xt - x_center) / x_scale
        diff = zt[None, :] - sv
        k = np.exp(-gamma * np.sum(diff * diff, axis=1))
        # df/dz = y_scale * sum_i coef_i * k_i * (-2 * gamma * (z - sv_i))
        df_dz = y_scale * (-2.0 * gamma) * ((coefs * k) @ diff)
        df_dx = df_dz / x_scale
        grad_avg += w * df_dx

    return delta * grad_avg


def _naive_dense_project(
    loci_df,
    attributions,
    window_sizes,
    half_n_windows,
    chrom_size,
    *,
    aggregate="sum",
    max_window_size=None,
):
    """Brute-force per-bp NumPy projection reference for a single chromosome."""
    n_per_strand = int(2 * np.sum(half_n_windows))
    plus = np.zeros(chrom_size, dtype=np.float64)
    minus = np.zeros(chrom_size, dtype=np.float64)
    counts = np.zeros(chrom_size, dtype=np.int64)

    included = [
        (int(W), int(H))
        for W, H in zip(window_sizes, half_n_windows)
        if max_window_size is None or int(W) <= max_window_size
    ]
    eff_max_dist = max((W * H for W, H in included), default=0)

    for i, center in enumerate(loci_df["center"].to_numpy(dtype=np.int64)):
        if eff_max_dist > 0:
            counts[max(0, center - eff_max_dist) : min(chrom_size, center)] += 1
            counts[
                max(0, center + 1) : min(chrom_size, center + 1 + eff_max_dist)
            ] += 1

        for strand_arr, offset in ((plus, 0), (minus, n_per_strand)):
            col = offset
            for W, H in zip(window_sizes, half_n_windows):
                W, H = int(W), int(H)
                if max_window_size is not None and W > max_window_size:
                    col += 2 * H
                    continue
                span = W * H
                for h in range(H):
                    lo = max(0, center - span + h * W)
                    hi = min(chrom_size, center - span + (h + 1) * W)
                    if hi > lo:
                        strand_arr[lo:hi] += attributions[i, col + h] / W
                for h in range(H):
                    lo = max(0, center + 1 + h * W)
                    hi = min(chrom_size, center + 1 + (h + 1) * W)
                    if hi > lo:
                        strand_arr[lo:hi] += attributions[i, col + H + h] / W
                col += 2 * H

    if aggregate == "mean":
        nz = counts > 0
        plus[nz] /= counts[nz]
        minus[nz] /= counts[nz]
    return plus, minus


def _intervals_to_dense(df, chrom_size):
    arr = np.zeros(chrom_size, dtype=np.float64)
    for row in df.itertuples(index=False):
        arr[int(row.start) : int(row.end)] = float(row.value)
    return arr


def test_to_kernel_model_matches_dreg_predict_and_zero_baseline(
    tmp_path, array_reader
):
    model, _ = _make_synthetic_dreg_model(tmp_path)
    km = explain.to_kernel_model(model)

    rng = np.random.default_rng(1)
    X = rng.uniform(0.01, 1.0, size=(12, model.n_features))
    np.testing.assert_allclose(km.predict(X), model.predict(X), rtol=1e-12, atol=1e-12)

    # Zero-signal baseline matches actual Stage-A extraction on empty bigWigs.
    bw_zero = array_reader({"chr1": np.zeros(5000, dtype=np.float32)})
    x_empty = features.extract_features(
        bw_zero, bw_zero, "chr1", 2500, model.window_sizes, model.half_n_windows
    )
    np.testing.assert_allclose(
        explain.zero_signal_baseline(model), x_empty, rtol=0.0, atol=1e-15
    )


@pytest.mark.parametrize("method", ["ig", "deeplift"])
@pytest.mark.parametrize("baseline", ["zero-signal", "mean"])
def test_explain_positions_exactness_completeness_and_multichunk(
    tmp_path, synthetic_bigwig_pair, method, baseline
):
    model, _ = _make_synthetic_dreg_model(tmp_path)
    plus_bw, minus_bw = synthetic_bigwig_pair
    bw_plus = BigWigReader(plus_bw)
    bw_minus = BigWigReader(minus_bw)

    loci = pd.DataFrame(
        {
            "chrom": ["chr1"] * 5,
            "center": [49700, 49900, 50000, 50150, 50300],
        }
    )

    phi, scores, base_score = explain.explain_positions(
        bw_plus,
        bw_minus,
        model,
        loci,
        method=method,
        baseline=baseline,
        backend_name="cpu",
        query_chunk=2,
    )
    assert phi.shape == (5, model.n_features)

    # Independent ground-truth predictions & completeness check
    X = features.extract_features_batch(
        bw_plus,
        bw_minus,
        "chr1",
        loci["center"].to_numpy(),
        model.window_sizes,
        model.half_n_windows,
    )
    preds = model.predict(X)
    ref_vec = explain._resolve_reference_vector(baseline, model)
    expected_base = float(model.predict(ref_vec[None, :])[0])
    assert base_score == pytest.approx(expected_base, rel=1e-12, abs=1e-12)
    np.testing.assert_allclose(scores, preds, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(
        phi.sum(axis=1), preds - expected_base, rtol=1e-11, atol=1e-11
    )

    # For IG, verify exact per-feature match against independent 64-pt GL IG.
    if method == "ig":
        for i in range(len(loci)):
            num_ig = _numerical_rbf_ig(model, X[i], ref_vec)
            np.testing.assert_allclose(phi[i], num_ig, rtol=1e-9, atol=1e-10)

    # Single-chunk vs multi-chunk exact parity.
    phi_single, _, _ = explain.explain_positions(
        bw_plus,
        bw_minus,
        model,
        loci,
        method=method,
        baseline=baseline,
        backend_name="cpu",
        query_chunk=100,
    )
    np.testing.assert_allclose(phi, phi_single, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("aggregate", ["sum", "mean"])
@pytest.mark.parametrize("max_window_size", [None, 50])
def test_sweep_line_projection_matches_naive_dense_reference(
    aggregate, max_window_size
):
    rng = np.random.default_rng(42)
    window_sizes = np.array([10, 50, 200], dtype=np.int64)
    half_n_windows = np.array([3, 2, 2], dtype=np.int64)
    n_features = 2 * int(2 * np.sum(half_n_windows))
    chrom_size = 2000

    # Include overlapping loci plus loci near 0 and chrom_size to test clamping.
    loci_df = pd.DataFrame(
        {
            "chrom": ["chr1", "chr1", "chr1", "chr1"],
            "center": [120, 800, 835, 1940],
        }
    )
    attr = rng.normal(0.0, 0.25, size=(len(loci_df), n_features))

    plus_df, minus_df = explain.project_attributions_to_intervals(
        loci_df,
        attr,
        window_sizes,
        half_n_windows,
        {"chr1": chrom_size},
        aggregate=aggregate,
        max_window_size=max_window_size,
    )

    ref_plus, ref_minus = _naive_dense_project(
        loci_df,
        attr,
        window_sizes,
        half_n_windows,
        chrom_size,
        aggregate=aggregate,
        max_window_size=max_window_size,
    )

    got_plus = _intervals_to_dense(plus_df, chrom_size)
    got_minus = _intervals_to_dense(minus_df, chrom_size)
    np.testing.assert_allclose(got_plus, ref_plus, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(got_minus, ref_minus, rtol=1e-12, atol=1e-13)

    # Intervals must be non-overlapping and strictly sorted within chromosome.
    for df in (plus_df, minus_df):
        if len(df) > 1:
            assert np.all(df["start"].to_numpy()[1:] >= df["end"].to_numpy()[:-1])


def test_projection_preserves_exact_integral_completeness():
    rng = np.random.default_rng(9)
    window_sizes = np.array([10, 50, 200], dtype=np.int64)
    half_n_windows = np.array([3, 2, 2], dtype=np.int64)
    n_features = 2 * int(2 * np.sum(half_n_windows))
    chrom_size = 5000

    # Interior loci (no chromosome boundary clipping): integral over + and -
    # bigWigs must equal the exact total attribution sum.
    loci_df = pd.DataFrame({"chrom": ["chr1", "chr1"], "center": [1500, 1545]})
    attr = rng.normal(0.0, 0.3, size=(2, n_features))

    plus_df, minus_df = explain.project_attributions_to_intervals(
        loci_df, attr, window_sizes, half_n_windows, {"chr1": chrom_size}, aggregate="sum"
    )
    total_plus = float(
        np.sum((plus_df["end"] - plus_df["start"]) * plus_df["value"])
    )
    total_minus = float(
        np.sum((minus_df["end"] - minus_df["start"]) * minus_df["value"])
    )
    assert total_plus + total_minus == pytest.approx(float(attr.sum()), rel=1e-12, abs=1e-12)


def test_load_loci_formats(tmp_path):
    # 1. Headerless dREG peak.full.bed.gz (uses column 6 center, not midpoint).
    peak_df = pd.DataFrame(
        {
            "chr": ["chr1", "chr1"],
            "start": [100, 500],
            "end": [300, 700],
            "score": [0.9, 0.8],
            "prob": [0.001, 0.01],
            "center": [135, 680],
        }
    )
    peak_path = str(tmp_path / "peaks.dREG.peak.full.bed.gz")
    io.write_bed_gz(peak_df, peak_path)
    loaded = explain.load_loci(peak_path)
    np.testing.assert_array_equal(loaded["center"].to_numpy(), [135, 680])

    # 2. Standard BED6 with strand in col 5 -> uses midpoint.
    bed6 = tmp_path / "regions.bed"
    bed6.write_text("chr1\t100\t300\tpeak1\t10\t+\nchr2\t500\t700\tpeak2\t20\t-\n")
    loaded_bed6 = explain.load_loci(str(bed6))
    np.testing.assert_array_equal(loaded_bed6["center"].to_numpy(), [200, 600])

    # 3. Headered TSV with center column.
    tsv = tmp_path / "loci.tsv"
    tsv.write_text("chrom\tstart\tend\tcenter\nchr1\t100\t300\t142\n")
    loaded_tsv = explain.load_loci(str(tsv))
    np.testing.assert_array_equal(loaded_tsv["center"].to_numpy(), [142])

    # 4. --step tiling across intervals.
    tiled = explain.load_loci(str(bed6), step=100)
    np.testing.assert_array_equal(tiled["center"].to_numpy(), [100, 200, 500, 600])
    assert list(tiled["chrom"]) == ["chr1", "chr1", "chr2", "chr2"]

    # 5. Empty file.
    empty = tmp_path / "empty.bed"
    empty.write_text("")
    loaded_empty = explain.load_loci(str(empty))
    assert len(loaded_empty) == 0


def test_run_explain_writes_bigwigs_only_by_default_and_optional_npz(
    tmp_path, synthetic_bigwig_pair
):
    model, model_path = _make_synthetic_dreg_model(tmp_path)
    plus_bw, minus_bw = synthetic_bigwig_pair
    loci_bed = tmp_path / "loci.bed"
    loci_bed.write_text("chr1\t49900\t50100\nchr1\t50100\t50300\n")

    # Default: bigWigs only, no .npz.
    prefix1 = str(tmp_path / "out_default")
    res1 = explain.run_explain(
        plus_bw,
        minus_bw,
        str(loci_bed),
        prefix1,
        svr_model_path=model_path,
        backend_name="cpu",
        check_input=False,
    )
    assert (tmp_path / "out_default.dREG.attr.plus.bw").exists()
    assert (tmp_path / "out_default.dREG.attr.minus.bw").exists()
    assert not (tmp_path / "out_default.dREG.attr.npz").exists()
    assert "features_npz" not in res1["outputs"]

    # Read back bigWigs via figwig and confirm exact integral completeness!
    r_plus = BigWigReader(str(tmp_path / "out_default.dREG.attr.plus.bw"))
    r_minus = BigWigReader(str(tmp_path / "out_default.dREG.attr.minus.bw"))
    vals_p = r_plus.read(["chr1"], [49000], width=2500, missing=0.0)[0].astype(np.float64)
    vals_m = r_minus.read(["chr1"], [49000], width=2500, missing=0.0)[0].astype(np.float64)
    # float32 bigWig storage precision (~1e-6)
    expected_total = float(res1["attributions"].sum())
    assert float(vals_p.sum() + vals_m.sum()) == pytest.approx(
        expected_total, rel=1e-5, abs=1e-5
    )

    # With save_features=True: also writes .npz.
    prefix2 = str(tmp_path / "out_with_npz")
    res2 = explain.run_explain(
        plus_bw,
        minus_bw,
        str(loci_bed),
        prefix2,
        svr_model_path=model_path,
        backend_name="cpu",
        save_features=True,
        check_input=False,
    )
    npz_path = tmp_path / "out_with_npz.dREG.attr.npz"
    assert npz_path.exists()
    data = np.load(npz_path, allow_pickle=False)
    np.testing.assert_allclose(data["attributions"], res2["attributions"])
    np.testing.assert_array_equal(data["center"], [50000, 50200])
    assert float(data["baseline_score"]) == pytest.approx(res2["baseline_score"])


def test_validate_explain_options_rejects_shapley_and_mlx_and_missing_pkg(monkeypatch):
    with pytest.raises(ValueError, match="shapley"):
        explain.validate_explain_options(method="shapley", backend_name="cpu")

    with pytest.raises(backend.BackendUnavailable, match="mlx"):
        explain.validate_explain_options(backend_name="mlx")

    # Simulate missing kernelexplain -> pipeline.run(..., explain_peaks=True)
    # must fail fast before opening bigWigs.
    monkeypatch.setitem(sys.modules, "kernelexplain", None)
    with pytest.raises(ImportError, match="kernelexplain"):
        pipeline.run(
            "nonexistent_plus.bw",
            "nonexistent_minus.bw",
            "unused_prefix",
            explain_peaks=True,
        )


def test_pipeline_explain_peaks_integration(
    tmp_path, synthetic_bigwig_pair, monkeypatch
):
    model, model_path = _make_synthetic_dreg_model(tmp_path)
    plus_bw, minus_bw = synthetic_bigwig_pair

    # Stub informative positions, densification, and peak calling so the full
    # pipeline + --explain-peaks lifecycle runs fast on the toy model.
    fake_infp = pd.DataFrame(
        {"chrom": ["chr1", "chr1"], "start": [49950, 50050], "end": [49951, 50051]}
    )
    fake_peaks = pd.DataFrame(
        {
            "chr": ["chr1", "chr1"],
            "start": [49900, 50050],
            "end": [50050, 50200],
            "score": [0.85, 0.72],
            "prob": [0.001, 0.01],
            "center": [49980, 50120],
        }
    )

    monkeypatch.setattr(
        pipeline.infp,
        "get_informative_positions",
        lambda *a, **kw: fake_infp.copy(),
    )
    monkeypatch.setattr(
        pipeline.peaks,
        "get_dense_infp",
        lambda infp_df, score_fn: (
            infp_df.assign(infp=1),
            pd.DataFrame({"chrom": ["chr1"], "start": [49900], "end": [50200]}),
            0.1,
        ),
    )
    monkeypatch.setattr(
        pipeline.peaks,
        "call_peaks",
        lambda *a, **kw: (fake_peaks.copy(), fake_peaks.copy()),
    )
    monkeypatch.setattr(
        pipeline,
        "_load_models",
        lambda svr_path, rf_path: (DREGModel(svr_path), types.SimpleNamespace()),
    )

    import numba
    import threadpoolctl

    prev_numba = numba.get_num_threads()
    prev_reader = io._N_JOBS
    out_prefix = str(tmp_path / "pipe_out")
    with threadpoolctl.threadpool_limits():
        res = pipeline.run(
            plus_bw,
            minus_bw,
            out_prefix,
            backend_name="numpy",
            svr_model_path=model_path,
            check_input=False,
            explain_peaks=True,
        )
    numba.set_num_threads(prev_numba)
    io.set_reader_threads(prev_reader)
    assert "peak_attributions" in res
    assert res["peak_attributions"]["attributions"].shape == (2, model.n_features)
    assert (tmp_path / "pipe_out.dREG.attr.plus.bw").exists()
    assert (tmp_path / "pipe_out.dREG.attr.minus.bw").exists()
    assert not (tmp_path / "pipe_out.dREG.attr.npz").exists()


def test_explain_positions_cupy_parity_and_host_sv_release(
    tmp_path, synthetic_bigwig_pair
):
    import kernelexplain as ke

    if not ke.cupy_available():
        pytest.skip("CuPy CUDA GPU not available")

    model_cpu, model_path = _make_synthetic_dreg_model(tmp_path, n_sv=64)
    plus_bw, minus_bw = synthetic_bigwig_pair
    bw_plus = BigWigReader(plus_bw)
    bw_minus = BigWigReader(minus_bw)
    loci = pd.DataFrame(
        {"chrom": ["chr1"] * 6, "center": [49750, 49850, 49950, 50050, 50150, 50250]}
    )

    phi_cpu, _, _ = explain.explain_positions(
        bw_plus,
        bw_minus,
        model_cpu,
        loci,
        method="ig",
        backend_name="cpu",
    )

    # Full float64 GPU parity
    model_gpu64 = DREGModel(model_path)
    phi_gpu64, _, _ = explain.explain_positions(
        bw_plus,
        bw_minus,
        model_gpu64,
        loci,
        method="ig",
        backend_name="cupy",
        float64=True,
        query_chunk=2,
        cupy_sv_chunk=32,
        release_host_sv=True,
    )
    assert model_gpu64.SV is None
    np.testing.assert_allclose(phi_gpu64, phi_cpu, rtol=1e-10, atol=1e-10)

    # Mixed float32/float64 GPU parity (default on CuPy) across multiple chunks
    # with host SV release after chunk 1.
    model_gpu32 = DREGModel(model_path)
    phi_gpu32, _, _ = explain.explain_positions(
        bw_plus,
        bw_minus,
        model_gpu32,
        loci,
        method="ig",
        backend_name="cupy",
        float64=False,
        query_chunk=2,
        cupy_sv_chunk=32,
        release_host_sv=True,
    )
    assert model_gpu32.SV is None
    np.testing.assert_allclose(phi_gpu32, phi_cpu, rtol=1e-4, atol=1e-4)
