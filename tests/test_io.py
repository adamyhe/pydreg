import numpy as np
import pandas as pd
import pytest
from figwig import BigWigReader, BigWigWriter

from pydreg import io


def test_windowed_sum_matches_manual_reshape(synthetic_bigwig_pair):
    plus_path, _ = synthetic_bigwig_pair
    bw = BigWigReader(plus_path)
    chrom_size = bw.chrom_sizes["chr1"]

    phase, window = 7, 100
    ws = io.windowed_sum(bw, "chr1", phase, window, chrom_size)
    n_bins = ws.shape[0]
    raw = io.fetch_raw(bw, "chr1", phase, phase + n_bins * window)
    manual = raw.reshape(n_bins, window).sum(axis=1)
    np.testing.assert_allclose(ws, manual)


def test_fetch_raw_zero_pads_out_of_bounds(synthetic_bigwig_pair):
    plus_path, _ = synthetic_bigwig_pair
    bw = BigWigReader(plus_path)
    raw = io.fetch_raw(bw, "chr1", -50, 50)
    assert raw.shape[0] == 100
    assert np.all(raw[:50] == 0)


def test_fetch_raw_zero_pads_past_chromosome_end(synthetic_bigwig_pair):
    plus_path, _ = synthetic_bigwig_pair
    bw = BigWigReader(plus_path)
    chrom_size = bw.chrom_sizes["chr1"]

    raw = io.fetch_raw(bw, "chr1", chrom_size - 50, chrom_size + 50)
    in_bounds = io.fetch_raw(bw, "chr1", chrom_size - 50, chrom_size)

    assert raw.shape[0] == 100
    assert not np.isnan(raw).any()
    np.testing.assert_array_equal(raw[:50], in_bounds)
    assert np.all(raw[50:] == 0)


def test_fetch_raw_zero_pads_both_chromosome_ends(synthetic_bigwig_pair):
    plus_path, _ = synthetic_bigwig_pair
    bw = BigWigReader(plus_path)
    chrom_size = bw.chrom_sizes["chr1"]

    raw = io.fetch_raw(bw, "chr1", -10, chrom_size + 10)

    assert raw.shape[0] == chrom_size + 20
    assert np.all(raw[:10] == 0) and np.all(raw[-10:] == 0)
    np.testing.assert_array_equal(raw[10:-10], io.fetch_raw(bw, "chr1", 0, chrom_size))


def test_fetch_raw_entirely_past_chromosome_end_returns_zeroes(synthetic_bigwig_pair):
    plus_path, _ = synthetic_bigwig_pair
    bw = BigWigReader(plus_path)
    chrom_size = bw.chrom_sizes["chr1"]

    raw = io.fetch_raw(bw, "chr1", chrom_size + 100, chrom_size + 200)

    assert raw.shape[0] == 100
    assert np.all(raw == 0)


def test_windowed_sum_raises_on_infinite_value(array_reader):
    signal = np.zeros(1000, dtype=np.float32)
    signal[123] = np.inf
    bw = array_reader({"chr1": signal})

    with pytest.raises(ValueError, match="infinite value on chr1"):
        io.windowed_sum(bw, "chr1", 0, 50, 1000)


def test_fetch_raw_missing_chromosome_returns_zeroes(tmp_path):
    path = str(tmp_path / "one_chrom.bw")
    with BigWigWriter(path, {"chr1": 1000}) as bw:
        bw.write(["chr1"], [10], np.array([1.0], dtype=np.float32), ends=[20])

    raw = io.fetch_raw(BigWigReader(path), "chrMissing", -25, 75)

    assert raw.shape[0] == 100
    assert np.all(raw == 0)


def test_windowed_sum_chunked_matches_unchunked(monkeypatch, synthetic_bigwig_pair):
    plus_path, _ = synthetic_bigwig_pair
    bw = BigWigReader(plus_path)
    chrom_size = bw.chrom_sizes["chr1"]

    phase, window = 7, 100
    unchunked = io.windowed_sum(bw, "chr1", phase, window, chrom_size)

    monkeypatch.setattr(io, "_WINDOWED_SUM_CHUNK_BP", 500)
    chunked = io.windowed_sum(bw, "chr1", phase, window, chrom_size)

    np.testing.assert_array_equal(unchunked, chunked)


def test_write_bed_gz_sorts_and_tabix_indexes(tmp_path):
    df = pd.DataFrame(
        {"chrom": ["chr1"] * 3, "start": [300, 100, 200], "end": [301, 101, 201], "score": [0.5, 0.9, 0.1]}
    )
    path = str(tmp_path / "out.bed.gz")
    result = io.write_bed_gz(df, path)
    assert result == path

    import pysam

    tbx = pysam.TabixFile(result)
    rows = list(tbx.fetch("chr1", 150, 250))
    assert rows == ["chr1\t200\t201\t0.1"]


def test_write_bigwig_roundtrips_int_coordinates(tmp_path):
    df = pd.DataFrame(
        {"chrom": ["chr1", "chr1"], "start": [0.0, 10.0], "end": [10.0, 20.0], "score": [1.5, 2.5]}
    )
    path = str(tmp_path / "out.bw")
    io.write_bigwig(path, {"chr1": 1000}, df)

    r = BigWigReader(path)
    vals = r.read(["chr1"], [0], width=20, missing=0.0)[0]
    np.testing.assert_allclose(vals[:10], 1.5, atol=1e-6)
    np.testing.assert_allclose(vals[10:], 2.5, atol=1e-6)


def _point_reads(size, n_reads, sign=1, seed=0):
    """Single-base 3' read counts: isolated 1s (and a few 2s) at random spots."""
    rng = np.random.default_rng(seed)
    vals = np.zeros(size, dtype=np.float32)
    pos = rng.choice(np.arange(0, size, 3), n_reads, replace=False)
    vals[pos] = rng.choice([1, 1, 1, 2], n_reads)
    return sign * vals


def test_check_bigwig_passes_point_read_counts(array_reader):
    bw = array_reader({
        "chr1": _point_reads(1_200_000, 50_000, sign=-1),
        "chr2": _point_reads(1_200_000, 50_000, sign=-1, seed=1),
        "chrM": np.full(16_569, 0.5, dtype=np.float32),  # <=100 kb: skipped
    })
    assert io.check_bigwig(bw) == []


def test_check_bigwig_flags_normalized_values(array_reader):
    bw = array_reader({"chr1": _point_reads(1_200_000, 50_000) * 0.37})
    assert any("non-integer" in f for f in io.check_bigwig(bw))


def test_check_bigwig_flags_mixed_signs(array_reader):
    vals = _point_reads(1_200_000, 50_000)
    vals[::2] *= -1
    assert any("mixes" in f for f in io.check_bigwig(array_reader({"chr1": vals})))


def test_check_bigwig_flags_region_mapped_reads(array_reader):
    def regions(seed):
        vals = np.zeros(1_200_000, dtype=np.float32)
        for s in np.random.default_rng(seed).choice(np.arange(0, 1_199_900, 100), 5_000, replace=False):
            vals[s:s + 30] = 1
        return vals

    bw = array_reader({"chr1": regions(0), "chr2": regions(1)})
    assert any("regions" in f for f in io.check_bigwig(bw))


def test_check_bigwig_point_check_needs_two_chromosomes(array_reader):
    """R only applies the point-read check when more than one chromosome
    has >=100 runs of 1s."""
    vals = np.zeros(1_200_000, dtype=np.float32)
    vals[: 1_200_000 // 100 * 100].reshape(-1, 100)[:, :30] = 1
    assert io.check_bigwig(array_reader({"chr1": vals})) == []


def test_restrict_to_chrom_bounds_drops_out_of_range_points(caplog):
    df = pd.DataFrame(
        {"chrom": ["chr1", "chr1", "chr1", "chr1", "chrX"],
         "start": [-100, 0, 999, 1000, 5],
         "end": [-99, 1, 1000, 1001, 6],
         "score": [1.0, 2.0, 3.0, 4.0, 5.0]}
    )
    with caplog.at_level("WARNING", logger="pydreg.io"):
        out = io.restrict_to_chrom_bounds(df, {"chr1": 1000}, label="points")
    assert out["start"].tolist() == [0, 999]
    assert out["score"].tolist() == [2.0, 3.0]
    assert "dropping 3 of 5 points" in caplog.text
    assert len(df) == 5  # input untouched


def test_restrict_to_chrom_bounds_clips_peaks():
    df = pd.DataFrame(
        {"chr": ["chr1", "chr1", "chr1", "chr1"],
         "start": [-50, 100, 950, 1000],
         "end": [20, 200, 1015, 1010],
         "score": [0.9, 0.8, 0.7, 0.6]}
    )
    out = io.restrict_to_chrom_bounds(df, {"chr1": 1000}, clip=True)
    assert out["start"].tolist() == [0, 100, 950]
    assert out["end"].tolist() == [20, 200, 1000]
    assert out["score"].tolist() == [0.9, 0.8, 0.7]
    assert out["start"].dtype == df["start"].dtype
    assert df["start"].tolist() == [-50, 100, 950, 1000]  # input untouched


def test_restrict_to_chrom_bounds_returns_in_bounds_input_unchanged(caplog):
    df = pd.DataFrame({"chrom": ["chr1"], "start": [0], "end": [1000], "score": [1.0]})
    with caplog.at_level("WARNING", logger="pydreg.io"):
        assert io.restrict_to_chrom_bounds(df, {"chr1": 1000}) is df
        assert io.restrict_to_chrom_bounds(df, {"chr1": 1000}, clip=True) is df
    assert caplog.text == ""
    assert io.restrict_to_chrom_bounds(None, {"chr1": 1000}) is None
