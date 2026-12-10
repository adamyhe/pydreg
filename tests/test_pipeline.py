import logging
import threading
import time

import numpy as np
import pandas as pd

from pydreg import pipeline


class _FakeModel:
    window_sizes = np.array([1])
    half_n_windows = np.array([1])


class _RecordingScorer:
    """predict(X) -> the sum of each row -- a trivial, checkable function
    of X, not just zeros, so a bug in how chunks/positions get sliced or
    reassembled would actually show up in the result."""

    backend = "fake"

    def predict(self, X):
        return X.sum(axis=1)


def _fake_extract_features_batch(
    bw_plus, bw_minus, chrom, centers, window_sizes, half_n_windows, **kwargs
):
    return np.asarray(centers, dtype=float)[:, None]


def test_iter_score_chunks_flattens_across_chromosomes_and_chunk_boundaries():
    bed_df = pd.DataFrame(
        {"chrom": ["chr1", "chr1", "chr1", "chr2", "chr2"], "start": [10, 20, 30, 5, 15]}
    )
    chunks = list(pipeline._iter_score_chunks(bed_df, "chrom", "start", chunk=2))

    assert [c[0] for c in chunks] == ["chr1", "chr1", "chr2"]
    np.testing.assert_array_equal(chunks[0][2], [10, 20])
    np.testing.assert_array_equal(chunks[1][2], [30])
    np.testing.assert_array_equal(chunks[2][2], [5, 15])
    # positions are bed_df's original integer index, not recomputed offsets
    np.testing.assert_array_equal(chunks[0][1], [0, 1])
    np.testing.assert_array_equal(chunks[2][1], [3, 4])


def test_score_positions_matches_naive_sequential_result_across_chunks_and_chromosomes(
    monkeypatch,
):
    monkeypatch.setattr(pipeline.features, "extract_features_batch", _fake_extract_features_batch)
    bed_df = pd.DataFrame(
        {"chrom": ["chr1", "chr1", "chr1", "chr2", "chr2"], "start": [10, 20, 30, 5, 15]}
    )

    scores = pipeline._score_positions(None, None, _FakeModel(), _RecordingScorer(), bed_df, chunk=2)

    # _RecordingScorer.predict sums each row of X, and _fake_extract_features_batch
    # returns [[center]] per row -- so the expected score IS each position's own
    # start value, in the DataFrame's original row order.
    np.testing.assert_array_equal(scores, [10, 20, 30, 5, 15])


def test_score_positions_logs_accumulated_extract_and_predict_seconds(monkeypatch, caplog):
    def slow_extract(
        bw_plus, bw_minus, chrom, centers, window_sizes, half_n_windows, **kwargs
    ):
        time.sleep(0.05)
        return np.asarray(centers, dtype=float)[:, None]

    class SlowScorer:
        backend = "fake"

        def predict(self, X):
            time.sleep(0.02)
            return X.sum(axis=1)

    monkeypatch.setattr(pipeline.features, "extract_features_batch", slow_extract)
    bed_df = pd.DataFrame({"chrom": ["chr1"] * 4, "start": list(range(4))})

    with caplog.at_level(logging.INFO, logger="pydreg.pipeline"):
        pipeline._score_positions(
            None, None, _FakeModel(), SlowScorer(), bed_df, chunk=2, desc="scoring testcase"
        )

    (record,) = [r for r in caplog.records if "scoring testcase" in r.getMessage()]
    message = record.getMessage()
    assert "extracting features" in message
    assert "scorer.predict" in message
    # 2 chunks each -- loose lower bounds (not tight equality) since this
    # is real wall-clock timing, not a mocked clock.
    extract_seconds = float(message.split("s extracting")[0].split()[-1])
    predict_seconds = float(message.split("s in scorer.predict")[0].split()[-1])
    assert extract_seconds >= 0.09
    assert predict_seconds >= 0.03


def test_score_positions_prefetches_next_chunk_while_scoring_current(monkeypatch):
    extract_started = []
    second_extract_started = threading.Event()
    predict_started = threading.Event()
    unblock_predict = threading.Event()

    def fake_extract(
        bw_plus, bw_minus, chrom, centers, window_sizes, half_n_windows, **kwargs
    ):
        extract_started.append(tuple(int(c) for c in centers))
        if len(extract_started) == 2:
            second_extract_started.set()
        return np.zeros((len(centers), 1))

    monkeypatch.setattr(pipeline.features, "extract_features_batch", fake_extract)

    class BlockingScorer:
        backend = "fake"

        def predict(self, X):
            predict_started.set()
            unblock_predict.wait(timeout=5)
            return np.zeros(len(X))

    bed_df = pd.DataFrame({"chrom": ["chr1"] * 6, "start": list(range(6))})
    result = {}

    def run():
        result["scores"] = pipeline._score_positions(
            None, None, _FakeModel(), BlockingScorer(), bed_df, chunk=2
        )

    t = threading.Thread(target=run)
    t.start()
    try:
        assert predict_started.wait(timeout=5), "first chunk's predict() never started"
        # While the first chunk's predict() is still blocked, the second
        # chunk's extraction should already be running in the background --
        # the actual overlap guarantee, not just "the whole call eventually
        # finishes correctly".
        assert second_extract_started.wait(timeout=5), (
            "second chunk's extraction did not start while the first "
            "chunk's predict() was still blocked -- prefetch isn't overlapping"
        )
    finally:
        unblock_predict.set()
        t.join(timeout=5)

    assert not t.is_alive()
    np.testing.assert_array_equal(result["scores"], np.zeros(6))


def test_resolve_query_chunk_uses_backend_specific_default():
    assert pipeline._resolve_query_chunk("numpy") == 4096
    assert pipeline._resolve_query_chunk("sklearn") == 50_000
    assert pipeline._resolve_query_chunk("cupy") == 4096
    assert pipeline._resolve_query_chunk("mlx") == 4096
    assert pipeline._resolve_query_chunk("cupy", query_chunk=123) == 123
    assert pipeline._resolve_query_chunk("numpy", query_chunk=123) == 123


def test_load_models_uses_local_paths_when_provided(monkeypatch):
    calls = []

    class LocalSVR:
        def __init__(self, path):
            calls.append(("svr-local", path))

        @classmethod
        def from_pretrained(cls):
            calls.append(("svr-pretrained", None))
            return cls("downloaded-svr")

    class LocalRF:
        def __init__(self, path):
            calls.append(("rf-local", path))

        @classmethod
        def from_pretrained(cls):
            calls.append(("rf-pretrained", None))
            return cls("downloaded-rf")

    monkeypatch.setattr(pipeline, "DREGModel", LocalSVR)
    monkeypatch.setattr(pipeline, "DREGPeakSplitForest", LocalRF)

    model, rf_model = pipeline._load_models("svr.safetensors.zst", "rf.safetensors.zst")

    assert isinstance(model, LocalSVR)
    assert isinstance(rf_model, LocalRF)
    assert calls == [
        ("svr-local", "svr.safetensors.zst"),
        ("rf-local", "rf.safetensors.zst"),
    ]


def test_load_models_keeps_pretrained_default(monkeypatch):
    calls = []

    class LocalSVR:
        def __init__(self, path):
            calls.append(("svr-local", path))

        @classmethod
        def from_pretrained(cls):
            calls.append(("svr-pretrained", None))
            return cls("downloaded-svr")

    class LocalRF:
        def __init__(self, path):
            calls.append(("rf-local", path))

        @classmethod
        def from_pretrained(cls):
            calls.append(("rf-pretrained", None))
            return cls("downloaded-rf")

    monkeypatch.setattr(pipeline, "DREGModel", LocalSVR)
    monkeypatch.setattr(pipeline, "DREGPeakSplitForest", LocalRF)

    pipeline._load_models()

    assert calls == [
        ("svr-pretrained", None),
        ("svr-local", "downloaded-svr"),
        ("rf-pretrained", None),
        ("rf-local", "downloaded-rf"),
    ]


def test_pipeline_runs_end_to_end_on_synthetic_signal(synthetic_bigwig_pair, tmp_path, dreg_model, rf_model):
    plus_path, minus_path = synthetic_bigwig_pair
    out_prefix = str(tmp_path / "out")

    result = pipeline.run(plus_path, minus_path, out_prefix, backend_name="numpy")

    assert len(result["dense_infp"]) > 0
    assert result["min_score"] > 0
    # The synthetic fixture has one strong, well-separated signal peak
    # around position 50,000 -- expect it to be called significant.
    assert result["peak_bed"] is not None
    assert len(result["peak_bed"]) >= 1
    hit = result["peak_bed"]
    assert ((hit["start"] < 50200) & (hit["end"] > 49800)).any()

    import os

    assert not os.path.exists(f"{out_prefix}.dREG.infp.bed.gz")
    assert os.path.exists(f"{out_prefix}.dREG.infp.bw")
    assert os.path.exists(f"{out_prefix}.dREG.peak.full.bed.gz")


class _FakeChromReader:
    def __init__(self, sizes):
        self.chrom_sizes = dict(sizes)


def _write_outputs_files(tmp_path, out_prefix, cores):
    dense_infp = pd.DataFrame(
        {
            "chrom": ["chr1"] * 4,
            "start": [0, 10, 20, 30],
            "end": [1, 11, 21, 31],
            "score": [0.1, 0.9, 0.2, 0.8],
            "infp": [1, 1, 1, 1],
        }
    )
    raw_peak = pd.DataFrame(
        {
            "chrom": ["chr1", "chr1"],
            "start": [0, 20],
            "end": [11, 31],
            "score": [0.9, 0.8],
            "prob": [0.01, 0.02],
        }
    )
    peak_bed = pd.DataFrame(
        {
            "chr": ["chr1", "chr1"],
            "start": [0, 20],
            "end": [11, 31],
            "score": [0.9, 0.8],
            "prob": [0.01, 0.02],
        }
    )
    bw_plus = _FakeChromReader({"chr1": 1000})
    pipeline._write_outputs(out_prefix, bw_plus, dense_infp, raw_peak, peak_bed, cores=cores)

    suffixes = [
        ".dREG.infp.bw",
        ".dREG.raw.peak.bed.gz",
        ".dREG.peak.full.bed.gz",
        ".dREG.peak.score.bed.gz",
        ".dREG.peak.score.bw",
        ".dREG.peak.prob.bed.gz",
        ".dREG.peak.prob.bw",
    ]
    return {suffix: f"{out_prefix}{suffix}" for suffix in suffixes}


def test_write_outputs_parallel_matches_serial(tmp_path):
    import gzip
    import os

    from figwig import BigWigReader

    serial_paths = _write_outputs_files(tmp_path, str(tmp_path / "serial"), cores=1)
    parallel_paths = _write_outputs_files(tmp_path, str(tmp_path / "parallel"), cores=4)

    assert not os.path.exists(f"{tmp_path / 'serial'}.dREG.infp.bed.gz")
    assert not os.path.exists(f"{tmp_path / 'parallel'}.dREG.infp.bed.gz")

    for suffix, serial_path in serial_paths.items():
        parallel_path = parallel_paths[suffix]
        assert os.path.exists(parallel_path)
        if suffix.endswith(".bw"):
            sr = BigWigReader(serial_path)
            pr = BigWigReader(parallel_path)
            np.testing.assert_array_equal(
                sr.read(["chr1"], [0], width=40, missing=0.0),
                pr.read(["chr1"], [0], width=40, missing=0.0),
            )
        else:
            with gzip.open(serial_path, "rt") as f:
                serial_content = f.read()
            with gzip.open(parallel_path, "rt") as f:
                parallel_content = f.read()
            assert serial_content == parallel_content


def test_write_outputs_drops_raw_peak_sentinel_rows(tmp_path):
    """run_dREG.R writes raw_peak[raw_peak$prob != -1, ]; so must pydreg."""
    import gzip

    dense_infp = pd.DataFrame(
        {"chrom": ["chr1"] * 2, "start": [0, 10], "end": [1, 11],
         "score": [0.9, 0.8], "infp": [1, 1]}
    )
    raw_peak = pd.DataFrame(
        {"chr": ["chr1", "chr1", "chr1"], "start": [0, 20, 40],
         "end": [11, 31, 51], "score": [0.9, 0.8, 0.7],
         "prob": [0.01, -1.0, 0.02]}
    )
    out_prefix = str(tmp_path / "out")
    pipeline._write_outputs(
        out_prefix, _FakeChromReader({"chr1": 1000}), dense_infp, raw_peak, None
    )
    with gzip.open(f"{out_prefix}.dREG.raw.peak.bed.gz", "rt") as f:
        rows = [line.split("\t") for line in f.read().splitlines()]
    assert [r[1] for r in rows] == ["0", "40"]
    assert len(raw_peak) == 3  # the in-memory result is left untouched


def test_write_outputs_survives_gap_filled_positions_outside_chromosome(tmp_path):
    """GitHub issue #40: find_gap_infp's score-scaled gap filling (ported
    as-is from R) places points past a chromosome's end and below 0, which
    used to crash the .dREG.infp.bw write. Every output must now be
    written, restricted to the chromosome, with in-memory results intact."""
    import gzip

    from figwig import BigWigReader

    from pydreg.peaks import find_gap_infp

    L = 25286936  # dm6 chr2R, the issue's failing chromosome
    infp = pd.DataFrame(
        {"chrom": ["chr2R"] * 4,
         "start": [100, 700, L - 786, L - 186],
         "end": [101, 701, L - 785, L - 185],
         "score": [0.1, 1.0, 1.0, 0.1]}
    )
    gap = find_gap_infp(infp, threshold=0.2)
    # The R-parity behavior that triggers the bug is still there upstream.
    assert (gap["start"] < 0).sum() == 2
    assert gap["end"].max() == 25286951

    gap["score"] = 0.5
    gap["infp"] = 0
    dense_infp = pd.concat([infp.assign(infp=1), gap], ignore_index=True)
    dense_infp = dense_infp.sort_values(["chrom", "start"]).reset_index(drop=True)
    peak_bed = pd.DataFrame(
        {"chr": ["chr2R", "chr2R"], "start": [-100, L - 786],
         "end": [701, L + 15], "score": [1.0, 1.0], "prob": [0.01, 0.02]}
    )
    raw_peak = peak_bed.rename(columns={"chr": "chrom"})
    dense_before = dense_infp.copy()
    peak_before = peak_bed.copy()

    out_prefix = str(tmp_path / "out")
    pipeline._write_outputs(
        out_prefix, _FakeChromReader({"chr2R": L}), dense_infp, raw_peak, peak_bed
    )

    r = BigWigReader(f"{out_prefix}.dREG.infp.bw")
    assert r.chrom_sizes == {"chr2R": L}
    n_in_bounds = int(((dense_infp["start"] >= 0) & (dense_infp["end"] <= L)).sum())
    head = r.read(["chr2R"], [0], width=2000, missing=0.0)[0]
    tail = r.read(["chr2R"], [L - 2000], width=2000, missing=0.0)[0]
    assert int((head != 0).sum() + (tail != 0).sum()) == n_in_bounds
    assert tail[-36] == 0.5  # last in-bounds gap point, at L - 36
    assert not tail[-35:].any()

    for suffix in ("raw.peak", "peak.full", "peak.score", "peak.prob"):
        with gzip.open(f"{out_prefix}.dREG.{suffix}.bed.gz", "rt") as f:
            rows = [line.split("\t") for line in f.read().splitlines()]
        assert [(int(x[1]), int(x[2])) for x in rows] == [(0, 701), (L - 786, L)]
    for suffix in ("peak.score", "peak.prob"):
        BigWigReader(f"{out_prefix}.dREG.{suffix}.bw")

    pd.testing.assert_frame_equal(dense_infp, dense_before)
    pd.testing.assert_frame_equal(peak_bed, peak_before)


def test_release_gpu_memory_frees_cupy_and_mlx_pools(monkeypatch):
    import sys
    import types

    calls = []
    fake_pool = types.SimpleNamespace(free_all_blocks=lambda: calls.append("cupy"))
    monkeypatch.setitem(
        sys.modules,
        "cupy",
        types.SimpleNamespace(get_default_memory_pool=lambda: fake_pool),
    )
    monkeypatch.setitem(
        sys.modules,
        "mlx.core",
        types.SimpleNamespace(clear_cache=lambda: calls.append("mlx")),
    )

    pipeline._release_gpu_memory("cupy")
    pipeline._release_gpu_memory("mlx")
    pipeline._release_gpu_memory("numpy")
    assert calls == ["cupy", "mlx"]
