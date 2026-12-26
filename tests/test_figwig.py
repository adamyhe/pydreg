"""Tests for figwig (.fw/.figwig) format detection, reliable track resolution
and multi-sample pairing, paired-strand reads, input validation, .fw outputs,
and end-to-end single-sample & batch execution for both pipeline and explain."""

import json
import logging
import os

import numpy as np
import pandas as pd
import pytest
from figwig import BigWigReader, FigWigReader, FigWigWriter
from safetensors.numpy import save_file

from pydreg import explain, features, infp, io, pipeline
from pydreg.models import DREGModel


def _write_fw_from_arrays(
    path,
    chrom_sizes,
    track_defs,
    arrays_by_chrom,
    *,
    groups=None,
    genome=None,
    attributes=None,
):
    """Helper to write a figwig file from `{chrom: (n_tracks, chrom_len)}`."""
    if groups is None:
        groups = [[t["name"] for t in track_defs]]
    with FigWigWriter(
        str(path),
        chrom_sizes,
        track_defs,
        genome=genome,
        attributes=attributes,
        groups=groups,
        n_jobs=1,
    ) as fw:
        for grp in groups:
            col_idxs = [
                next(i for i, t in enumerate(track_defs) if t["name"] == name)
                for name in grp
            ]
            for chrom, length in chrom_sizes.items():
                mat = arrays_by_chrom[chrom][col_idxs]  # (len(grp), length)
                fw.write([chrom], [0], mat[None, :, :], tracks=grp)
    return str(path)


def _bw_pair_to_fw(
    plus_bw_path,
    minus_bw_path,
    fw_path,
    *,
    plus_meta=None,
    minus_meta=None,
    reverse_order=False,
    dtype="float32",
    groups=None,
    extra_tracks=None,
    genome="hg38",
):
    """Convert a bigWig pair into a figwig file with configurable track order,
    metadata, dtype, grouping, and extra decoy tracks."""
    bw_p = BigWigReader(plus_bw_path)
    bw_m = BigWigReader(minus_bw_path)
    sizes = dict(bw_p.chrom_sizes)

    p_meta = {"name": "sample.+", "dtype": dtype, "strand": "+"}
    m_meta = {"name": "sample.-", "dtype": dtype, "strand": "-"}
    if plus_meta is not None:
        p_meta = dict(plus_meta)
    if minus_meta is not None:
        m_meta = dict(minus_meta)

    track_defs = [m_meta, p_meta] if reverse_order else [p_meta, m_meta]
    if extra_tracks:
        track_defs = list(track_defs) + [dict(t) for t in extra_tracks]

    arrays = {}
    for chrom, length in sizes.items():
        p_arr = bw_p.read([chrom], [0], length, missing=0.0)[0]
        m_arr = bw_m.read([chrom], [0], length, missing=0.0)[0]
        if dtype.startswith(("int", "uint")):
            p_arr = np.rint(p_arr).astype(dtype)
            m_arr = np.rint(m_arr).astype(dtype)
        else:
            p_arr = p_arr.astype(dtype)
            m_arr = m_arr.astype(dtype)
        rows = [m_arr, p_arr] if reverse_order else [p_arr, m_arr]
        if extra_tracks:
            for t in extra_tracks:
                t_dtype = t.get("dtype", dtype)
                rows.append(np.zeros(length, dtype=t_dtype))
        # Cast to common float64 only if mixed dtypes, else stack natively
        if len({r.dtype for r in rows}) == 1:
            arrays[chrom] = np.stack(rows, axis=0)
        else:
            arrays[chrom] = np.stack([r.astype(np.float64) for r in rows], axis=0)

    if groups is None:
        groups = [[t["name"]] for t in track_defs] if extra_tracks else [[t["name"] for t in track_defs]]
    return _write_fw_from_arrays(fw_path, sizes, track_defs, arrays, groups=groups, genome=genome)


def _make_toy_svr_model(tmp_path, *, n_sv=32, seed=11):
    rng = np.random.default_rng(seed)
    window_sizes = np.array([10, 50, 200], dtype=int)
    half_n_windows = np.array([3, 2, 2], dtype=int)
    n_features = 2 * int(2 * np.sum(half_n_windows))
    path = tmp_path / "toy_svr.safetensors"
    save_file(
        {
            "support_vectors": rng.normal(0.0, 0.8, size=(n_sv, n_features)).astype(np.float64),
            "dual_coef": rng.normal(0.0, 0.4, size=(n_sv,)).astype(np.float64),
            "x_center": rng.uniform(0.1, 0.5, size=(n_features,)).astype(np.float64),
            "x_scale": rng.uniform(0.2, 0.6, size=(n_features,)).astype(np.float64),
        },
        str(path),
        metadata={
            "n_sv": str(n_sv),
            "n_features": str(n_features),
            "gamma": "0.08",
            "rho": "0.15",
            "y_center": "0.35",
            "y_scale": "0.42",
            "gdm_window_sizes": json.dumps(window_sizes.tolist()),
            "gdm_half_nWindows": json.dumps(half_n_windows.tolist()),
        },
    )
    return DREGModel(str(path)), str(path)


# ---------------------------------------------------------------------------
# Format detection
# ---------------------------------------------------------------------------


def test_is_figwig_path_detects_magic_and_extensions(tmp_path, synthetic_bigwig_pair):
    plus_bw, minus_bw = synthetic_bigwig_pair
    fw_path = _bw_pair_to_fw(plus_bw, minus_bw, tmp_path / "sample.fw")
    figwig_ext = _bw_pair_to_fw(plus_bw, minus_bw, tmp_path / "sample.figWig")
    no_ext = _bw_pair_to_fw(plus_bw, minus_bw, tmp_path / "mystery_file")

    # Magic-byte detection works regardless of extension
    assert io.is_figwig_path(fw_path)
    assert io.is_figwig_path(figwig_ext)
    assert io.is_figwig_path(no_ext)
    assert io.is_figwig_path(FigWigReader(fw_path))
    assert not io.is_figwig_path(plus_bw)
    assert io.is_bigwig_path(plus_bw)

    # A bigWig renamed to .fw is still detected by magic as NOT figwig
    misnamed = tmp_path / "actually_bigwig.fw"
    misnamed.write_bytes(open(plus_bw, "rb").read())
    assert not io.is_figwig_path(str(misnamed))
    assert io.is_bigwig_path(str(misnamed))

    # Non-existent files fall back to case-insensitive extension check
    assert io.is_figwig_path(str(tmp_path / "future.fw"))
    assert io.is_figwig_path(str(tmp_path / "future.FW"))
    assert io.is_figwig_path(str(tmp_path / "future.figwig"))
    assert io.is_figwig_path(str(tmp_path / "future.figWig"))
    assert not io.is_figwig_path(str(tmp_path / "future.bw"))


# ---------------------------------------------------------------------------
# Single-pair track resolution & guardrails
# ---------------------------------------------------------------------------


def test_resolve_figwig_pair_by_strand_metadata_ignores_track_order(
    tmp_path, synthetic_bigwig_pair, caplog
):
    plus_bw, minus_bw = synthetic_bigwig_pair
    fw_path = _bw_pair_to_fw(
        plus_bw,
        minus_bw,
        tmp_path / "reversed.fw",
        plus_meta={"name": "k562.+", "dtype": "float32", "strand": "+", "cell": "K562"},
        minus_meta={"name": "k562.-", "dtype": "float32", "strand": "-", "cell": "K562"},
        reverse_order=True,
    )
    with caplog.at_level(logging.WARNING, logger="pydreg.io"):
        pair = io.resolve_figwig_pair(fw_path)

    assert pair.plus.track_name == "k562.+"
    assert pair.minus.track_name == "k562.-"
    assert pair.plus.track_id == 1
    assert pair.minus.track_id == 0
    assert pair.metadata == {"cell": "K562"}
    assert pair.sample == "k562"
    assert caplog.text == ""  # no warning when strand metadata is present


@pytest.mark.parametrize(
    ("plus_name", "minus_name"),
    [
        ("K562.+", "K562.-"),
        ("K562_plus", "K562_minus"),
        ("K562.pl", "K562.mn"),
        ("K562_fwd", "K562_rev"),
        ("plus", "minus"),
    ],
)
def test_resolve_figwig_pair_same_stem_suffix_fallback_warns(
    tmp_path, synthetic_bigwig_pair, caplog, plus_name, minus_name
):
    plus_bw, minus_bw = synthetic_bigwig_pair
    fw_path = _bw_pair_to_fw(
        plus_bw,
        minus_bw,
        tmp_path / "no_meta.fw",
        plus_meta={"name": plus_name, "dtype": "float32"},
        minus_meta={"name": minus_name, "dtype": "float32"},
        reverse_order=True,
    )
    with caplog.at_level(logging.WARNING, logger="pydreg.io"):
        pair = io.resolve_figwig_pair(fw_path)

    assert pair.plus.track_name == plus_name
    assert pair.minus.track_name == minus_name
    assert "no 'strand' metadata" in caplog.text


def test_resolve_figwig_pair_refuses_ambiguous_names_and_order_guessing(
    tmp_path, synthetic_bigwig_pair
):
    plus_bw, minus_bw = synthetic_bigwig_pair
    # Unrelated names, no strand metadata -> must NOT assume tracks[0]=plus
    fw_arb = _bw_pair_to_fw(
        plus_bw,
        minus_bw,
        tmp_path / "arbitrary.fw",
        plus_meta={"name": "track_a", "dtype": "float32"},
        minus_meta={"name": "track_b", "dtype": "float32"},
    )
    with pytest.raises(ValueError, match="cannot unambiguously determine plus/minus"):
        io.resolve_figwig_pair(fw_arb)

    # Different stems with complementary suffixes -> must fail closed
    fw_diff_stem = _bw_pair_to_fw(
        plus_bw,
        minus_bw,
        tmp_path / "diff_stem.fw",
        plus_meta={"name": "sampleA.plus", "dtype": "float32"},
        minus_meta={"name": "sampleB.minus", "dtype": "float32"},
    )
    with pytest.raises(ValueError, match="cannot unambiguously determine plus/minus"):
        io.resolve_figwig_pair(fw_diff_stem)

    # Mismatched suffix families -> must fail closed
    fw_mixed_suf = _bw_pair_to_fw(
        plus_bw,
        minus_bw,
        tmp_path / "mixed_suf.fw",
        plus_meta={"name": "sample.plus", "dtype": "float32"},
        minus_meta={"name": "sample_mn", "dtype": "float32"},
    )
    with pytest.raises(ValueError, match="cannot unambiguously determine plus/minus"):
        io.resolve_figwig_pair(fw_mixed_suf)


def test_resolve_figwig_pair_select_and_explicit_tracks(tmp_path, synthetic_bigwig_pair):
    plus_bw, minus_bw = synthetic_bigwig_pair
    fw_path = _bw_pair_to_fw(
        plus_bw,
        minus_bw,
        tmp_path / "multi.fw",
        plus_meta={"name": "s1.+", "dtype": "float32", "strand": "+", "assay": "PRO-seq", "rep": 1},
        minus_meta={"name": "s1.-", "dtype": "float32", "strand": "-", "assay": "PRO-seq", "rep": 1},
        extra_tracks=[
            {"name": "atac", "dtype": "float32", "assay": "ATAC-seq", "rep": 1},
        ],
    )

    # Without --select or explicit tracks, 3 tracks fail closed with hint
    with pytest.raises(ValueError, match="expected exactly 2 candidate tracks.*found 3"):
        io.resolve_figwig_pair(fw_path)

    # --select with CLI strings matches both str and int metadata values
    pair = io.resolve_figwig_pair(fw_path, select=["assay=PRO-seq", "rep=1"])
    assert pair.plus.track_name == "s1.+"
    assert pair.minus.track_name == "s1.-"

    # Explicit track names work
    pair_exp = io.resolve_figwig_pair(fw_path, plus_track="s1.+", minus_track="s1.-")
    assert pair_exp.plus.track_name == "s1.+"
    assert pair_exp.minus.track_name == "s1.-"

    # Explicit integer indices work when allow_int_index=True, rejected when False
    pair_idx = io.resolve_figwig_pair(fw_path, plus_track=0, minus_track=1, allow_int_index=True)
    assert pair_idx.plus.track_name == "s1.+"
    with pytest.raises(TypeError, match="must be a track name string"):
        io.resolve_figwig_pair(fw_path, plus_track=0, minus_track=1, allow_int_index=False)

    # Contradictory strand metadata rejected even with explicit selection
    with pytest.raises(ValueError, match="contradictory metadata strand"):
        io.resolve_figwig_pair(fw_path, plus_track="s1.-", minus_track="s1.+")

    # Same track for both strands rejected
    with pytest.raises(ValueError, match="same track"):
        io.resolve_figwig_pair(fw_path, plus_track="s1.+", minus_track="s1.+")

    # Only one of plus/minus track rejected
    with pytest.raises(ValueError, match="both --plus-track and --minus-track"):
        io.resolve_figwig_pair(fw_path, plus_track="s1.+")

    # Combining select and explicit tracks rejected
    with pytest.raises(ValueError, match="cannot combine --select"):
        io.resolve_figwig_pair(
            fw_path, plus_track="s1.+", minus_track="s1.-", select={"assay": "PRO-seq"}
        )


def test_open_signal_pair_rejects_single_bigwig_or_two_figwigs(
    tmp_path, synthetic_bigwig_pair
):
    plus_bw, minus_bw = synthetic_bigwig_pair
    fw_path = _bw_pair_to_fw(plus_bw, minus_bw, tmp_path / "sample.fw")

    with pytest.raises(ValueError, match="bigWig file, not a figwig"):
        io.open_signal_pair(plus_bw, None)

    with pytest.raises(ValueError, match="pass a single figwig path"):
        io.open_signal_pair(fw_path, fw_path)

    with pytest.raises(ValueError, match="only valid for figwig"):
        io.open_signal_pair(plus_bw, minus_bw, plus_track="a", minus_track="b")


# ---------------------------------------------------------------------------
# Input validation (check_bigwig / check_signal_pair) on figwig tracks
# ---------------------------------------------------------------------------


def test_check_signal_pair_catches_swapped_negative_plus_and_mixed_signs(tmp_path):
    sizes = {"chr1": 10_000}
    pos = np.zeros(10_000, dtype=np.int16)
    pos[100:200:5] = 1
    neg = -pos

    # Valid pair: positive plus, negative minus
    good_fw = _write_fw_from_arrays(
        tmp_path / "good.fw",
        sizes,
        [
            {"name": "s.+", "dtype": "int16", "strand": "+"},
            {"name": "s.-", "dtype": "int16", "strand": "-"},
        ],
        {"chr1": np.stack([pos, neg], axis=0)},
    )
    io.check_signal_pair(io.resolve_figwig_pair(good_fw))

    # Valid bam2fw-style pair: positive uint16 on BOTH strands
    bam2fw_style = _write_fw_from_arrays(
        tmp_path / "bam2fw.fw",
        sizes,
        [
            {"name": "s.+", "dtype": "uint16", "strand": "+"},
            {"name": "s.-", "dtype": "uint16", "strand": "-"},
        ],
        {"chr1": np.stack([pos.astype(np.uint16), pos.astype(np.uint16)], axis=0)},
    )
    io.check_signal_pair(io.resolve_figwig_pair(bam2fw_style))

    # Swapped sign: negative values labeled as plus strand -> caught!
    swapped_fw = _write_fw_from_arrays(
        tmp_path / "swapped.fw",
        sizes,
        [
            {"name": "s.+", "dtype": "int16", "strand": "+"},
            {"name": "s.-", "dtype": "int16", "strand": "-"},
        ],
        {"chr1": np.stack([neg, pos], axis=0)},
    )
    with pytest.raises(ValueError, match="negative values on the plus strand"):
        io.check_signal_pair(io.resolve_figwig_pair(swapped_fw))

    # Mixed signs on one track -> caught via exact whole-genome stats even on 10kb chrom
    mixed = pos.copy()
    mixed[500] = -2
    mixed_fw = _write_fw_from_arrays(
        tmp_path / "mixed.fw",
        sizes,
        [
            {"name": "s.+", "dtype": "int16", "strand": "+"},
            {"name": "s.-", "dtype": "int16", "strand": "-"},
        ],
        {"chr1": np.stack([mixed, neg], axis=0)},
    )
    with pytest.raises(ValueError, match="mixes positive and negative"):
        io.check_signal_pair(io.resolve_figwig_pair(mixed_fw))


# ---------------------------------------------------------------------------
# Exact numerical parity: figwig vs bigWig across io, infp, features, NaNs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shared_group", [True, False])
def test_figwig_io_infp_and_features_match_bigwig_identically(
    tmp_path, synthetic_bigwig_pair, shared_group
):
    plus_bw, minus_bw = synthetic_bigwig_pair
    groups = [["sample.+", "sample.-"]] if shared_group else [["sample.+"], ["sample.-"]]
    fw_path = _bw_pair_to_fw(
        plus_bw, minus_bw, tmp_path / "parity.fw", groups=groups, reverse_order=True
    )

    bw_pair = io.open_signal_pair(plus_bw, minus_bw)
    fw_pair = io.open_signal_pair(fw_path, None)

    # windowed_sum & windowed_sum_pair
    bw_wp, bw_wm = io.windowed_sum_pair(bw_pair.plus, bw_pair.minus, "chr1", 0, 50, 100_000)
    fw_wp, fw_wm = io.windowed_sum_pair(fw_pair.plus, fw_pair.minus, "chr1", 0, 50, 100_000)
    np.testing.assert_allclose(fw_wp, bw_wp, rtol=0, atol=1e-12)
    np.testing.assert_allclose(fw_wm, bw_wm, rtol=0, atol=1e-12)

    # fetch_raw & fetch_raw_pair including negative start and past chrom end
    for lo, hi in ((0, 2000), (-50, 150), (99_900, 100_100), (49_000, 51_000)):
        fp, fm = io.fetch_raw_pair(fw_pair.plus, fw_pair.minus, "chr1", lo, hi, dtype=np.float32)
        bp = io.fetch_raw(bw_pair.plus, "chr1", lo, hi, dtype=np.float32)
        bm = io.fetch_raw(bw_pair.minus, "chr1", lo, hi, dtype=np.float32)
        np.testing.assert_array_equal(fp, bp)
        np.testing.assert_array_equal(fm, bm)

    # Missing chromosome returns zeroes
    mp, mm = io.fetch_raw_pair(fw_pair.plus, fw_pair.minus, "chrMissing", 0, 100, dtype=np.float32)
    assert np.all(mp == 0) and np.all(mm == 0)

    # Informative positions identical
    bw_infp = infp.get_informative_positions(bw_pair.plus, bw_pair.minus)
    fw_infp = infp.get_informative_positions(fw_pair.plus, fw_pair.minus)
    pd.testing.assert_frame_equal(fw_infp, bw_infp)

    # Multi-scale features identical
    centers = np.array([0, 100, 49_800, 50_000, 50_200, 99_950])
    window_sizes = [10, 25, 50]
    half_n_windows = [10, 10, 10]
    X_bw = features.extract_features_batch(
        bw_pair.plus, bw_pair.minus, "chr1", centers, window_sizes, half_n_windows
    )
    X_fw = features.extract_features_batch(
        fw_pair.plus, fw_pair.minus, "chr1", centers, window_sizes, half_n_windows
    )
    np.testing.assert_array_equal(X_fw, X_bw)

    # Pre-scoped single-track FigWigReader(path, tracks=...) also works directly
    r_plus = FigWigReader(fw_path, tracks="sample.+")
    r_minus = FigWigReader(fw_path, tracks="sample.-")
    scoped_pair = io.open_signal_pair(r_plus, r_minus)
    X_scoped = features.extract_features_batch(
        scoped_pair.plus, scoped_pair.minus, "chr1", centers, window_sizes, half_n_windows
    )
    np.testing.assert_array_equal(X_scoped, X_bw)


def test_figwig_float_track_with_nans_cleans_nans_like_bigwig(tmp_path):
    """Files written with `figwig bw2fw --missing nan` store NaN on uncovered
    bases; pydreg must treat those NaNs as 0.0 identically to BigWigReader."""
    sizes = {"chr1": 1000}
    plus = np.full(1000, np.nan, dtype=np.float32)
    minus = np.full(1000, np.nan, dtype=np.float32)
    plus[100] = 4.0
    plus[105] = 2.0
    minus[102] = -3.0

    fw_path = _write_fw_from_arrays(
        tmp_path / "with_nans.fw",
        sizes,
        [
            {"name": "p.+", "dtype": "float32", "strand": "+"},
            {"name": "p.-", "dtype": "float32", "strand": "-"},
        ],
        {"chr1": np.stack([plus, minus], axis=0)},
        attributes={"missing": "nan"},
    )
    pair = io.resolve_figwig_pair(fw_path)
    fp, fm = io.fetch_raw_pair(pair.plus, pair.minus, "chr1", 90, 120, dtype=np.float32)
    assert not np.isnan(fp).any() and not np.isnan(fm).any()
    assert fp[10] == 4.0 and fp[15] == 2.0 and fp[0] == 0.0
    assert fm[12] == -3.0 and fm[0] == 0.0

    wp, wm = io.windowed_sum_pair(pair.plus, pair.minus, "chr1", 0, 50, 1000)
    assert not np.isnan(wp).any() and not np.isnan(wm).any()
    assert wp[2] == 6.0 and wm[2] == -3.0 and wp[0] == 0.0


# ---------------------------------------------------------------------------
# Multi-sample pairing (resolve_figwig_pairs)
# ---------------------------------------------------------------------------


def test_resolve_figwig_pairs_group_by_and_all_samples(tmp_path, synthetic_bigwig_pair):
    plus_bw, minus_bw = synthetic_bigwig_pair
    bw_p = BigWigReader(plus_bw)
    bw_m = BigWigReader(minus_bw)
    p_arr = bw_p.read(["chr1"], [0], 100_000, missing=0.0)[0]
    m_arr = bw_m.read(["chr1"], [0], 100_000, missing=0.0)[0]

    fw_path = _write_fw_from_arrays(
        tmp_path / "cohort.fw",
        {"chr1": 100_000},
        [
            {"name": "K562_r1.+", "dtype": "float32", "strand": "+", "assay": "PRO-seq", "biosample": "K562", "rep": 1},
            {"name": "K562_r1.-", "dtype": "float32", "strand": "-", "assay": "PRO-seq", "biosample": "K562", "rep": 1},
            {"name": "GM_r2.-", "dtype": "float32", "strand": "-", "assay": "PRO-seq", "biosample": "GM12878", "rep": 2},
            {"name": "GM_r2.+", "dtype": "float32", "strand": "+", "assay": "PRO-seq", "biosample": "GM12878", "rep": 2},
            {"name": "K562_atac", "dtype": "float32", "assay": "ATAC-seq", "biosample": "K562", "rep": 1},
        ],
        {"chr1": np.stack([p_arr, m_arr, m_arr, p_arr, p_arr], axis=0)},
        groups=[["K562_r1.+", "K562_r1.-"], ["GM_r2.-", "GM_r2.+"], ["K562_atac"]],
    )

    # Multi-key group_by with select filter
    pairs = io.resolve_figwig_pairs(
        fw_path, select={"assay": "PRO-seq"}, group_by=["biosample", "rep"]
    )
    assert [p.sample for p in pairs] == ["K562_1", "GM12878_2"]
    assert pairs[0].plus.track_name == "K562_r1.+"
    assert pairs[0].minus.track_name == "K562_r1.-"
    assert pairs[1].plus.track_name == "GM_r2.+"
    assert pairs[1].minus.track_name == "GM_r2.-"
    assert pairs[1].metadata == {"assay": "PRO-seq", "biosample": "GM12878", "rep": 2}

    # --all-samples (group_by=None) with select filter
    pairs_auto = io.resolve_figwig_pairs(fw_path, select=["assay=PRO-seq"])
    assert [p.sample for p in pairs_auto] == ["K562_r1", "GM_r2"]

    # Without --select, the unstranded ATAC track causes fail-closed error
    with pytest.raises(ValueError, match="do not have a recognized strand suffix"):
        io.resolve_figwig_pairs(fw_path)


def test_resolve_figwig_pairs_rejects_unsafe_sample_names_and_orphans(tmp_path):
    sizes = {"chr1": 1000}
    z = np.zeros(1000, dtype=np.float32)

    # Orphan track
    fw_orphan = _write_fw_from_arrays(
        tmp_path / "orphan.fw",
        sizes,
        [
            {"name": "s1.+", "dtype": "float32", "strand": "+", "sample": "s1"},
            {"name": "s1.-", "dtype": "float32", "strand": "-", "sample": "s1"},
            {"name": "s2.+", "dtype": "float32", "strand": "+", "sample": "s2"},
        ],
        {"chr1": np.stack([z, z, z], axis=0)},
    )
    with pytest.raises(ValueError, match="has 1 tracks"):
        io.resolve_figwig_pairs(fw_orphan, group_by="sample")

    # Path-traversal sample name rejected
    fw_bad_name = _write_fw_from_arrays(
        tmp_path / "badname.fw",
        sizes,
        [
            {"name": "a.+", "dtype": "float32", "strand": "+", "sample": "../evil"},
            {"name": "a.-", "dtype": "float32", "strand": "-", "sample": "../evil"},
        ],
        {"chr1": np.stack([z, z], axis=0)},
    )
    with pytest.raises(ValueError, match="not filesystem-safe"):
        io.resolve_figwig_pairs(fw_bad_name, group_by="sample")


# ---------------------------------------------------------------------------
# .fw outputs & end-to-end single-sample + batch pipeline
# ---------------------------------------------------------------------------


def test_pipeline_write_outputs_fw_and_both(tmp_path):
    dense_infp = pd.DataFrame(
        {
            "chrom": ["chr1"] * 4,
            "start": [0, 10, 20, 30],
            "end": [1, 11, 21, 31],
            "score": [-0.25, 0.9, 0.2, 0.8],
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

    class _ChromReader:
        chrom_sizes = {"chr1": 1000}

    # output_format="fw": writes .dREG.fw + .bed.gz, no .bw
    fw_prefix = str(tmp_path / "fw_only")
    pipeline._write_outputs(
        fw_prefix,
        _ChromReader(),
        dense_infp,
        raw_peak,
        peak_bed,
        output_format="fw",
        track_metadata={"cell": "K562"},
        genome="hg38",
    )
    assert os.path.exists(f"{fw_prefix}.dREG.fw")
    assert os.path.exists(f"{fw_prefix}.dREG.peak.full.bed.gz")
    assert not os.path.exists(f"{fw_prefix}.dREG.infp.bw")
    assert not os.path.exists(f"{fw_prefix}.dREG.peak.score.bw")

    # output_format="both": values in .dREG.fw match .bw identically
    both_prefix = str(tmp_path / "both")
    pipeline._write_outputs(
        both_prefix,
        _ChromReader(),
        dense_infp,
        raw_peak,
        peak_bed,
        output_format="both",
        track_metadata={"cell": "K562"},
        genome="hg38",
    )
    r_fw = FigWigReader(f"{both_prefix}.dREG.fw")
    assert r_fw.genome == "hg38"
    assert r_fw.attributes["tool"] == "pydreg"
    assert [t["name"] for t in r_fw.tracks] == ["infp", "peak_score", "peak_prob"]
    assert all(t["cell"] == "K562" for t in r_fw.tracks)

    for track_name, bw_suffix in (
        ("infp", ".dREG.infp.bw"),
        ("peak_score", ".dREG.peak.score.bw"),
        ("peak_prob", ".dREG.peak.prob.bw"),
    ):
        bw_vals = BigWigReader(f"{both_prefix}{bw_suffix}").read(
            ["chr1"], [0], 50, missing=0.0
        )[0]
        fw_vals = r_fw.read(["chr1"], [0], 50, tracks=track_name)[0]
        np.testing.assert_allclose(fw_vals, bw_vals, rtol=0, atol=1e-6)

    # Empty peak_bed still writes valid 3-track .fw
    empty_prefix = str(tmp_path / "empty_peaks")
    pipeline._write_outputs(
        empty_prefix, _ChromReader(), dense_infp, None, None, output_format="fw"
    )
    r_empty = FigWigReader(f"{empty_prefix}.dREG.fw")
    assert [t["name"] for t in r_empty.tracks] == ["infp", "peak_score", "peak_prob"]
    assert r_empty.stats[1]["nonzero"] == 0
    assert r_empty.stats[2]["nonzero"] == 0


def test_pipeline_run_figwig_matches_bigwig_end_to_end(
    synthetic_bigwig_pair, tmp_path, dreg_model, rf_model
):
    plus_bw, minus_bw = synthetic_bigwig_pair
    fw_path = _bw_pair_to_fw(
        plus_bw,
        minus_bw,
        tmp_path / "input.figWig",
        plus_meta={"name": "lib.+", "dtype": "float32", "strand": "+", "assay": "PRO-seq"},
        minus_meta={"name": "lib.-", "dtype": "float32", "strand": "-", "assay": "PRO-seq"},
        reverse_order=True,
    )

    res_bw = pipeline.run(
        plus_bw, minus_bw, str(tmp_path / "bw_out"), backend_name="numpy", seed=0
    )
    res_fw = pipeline.run(
        fw_path,
        None,
        str(tmp_path / "fw_out"),
        backend_name="numpy",
        seed=0,
        output_format="both",
    )

    pd.testing.assert_frame_equal(res_fw["dense_infp"], res_bw["dense_infp"])
    pd.testing.assert_frame_equal(res_fw["peak_bed"], res_bw["peak_bed"])
    assert res_fw["min_score"] == res_bw["min_score"]

    r_out = FigWigReader(str(tmp_path / "fw_out.dREG.fw"))
    assert [t["name"] for t in r_out.tracks] == ["infp", "peak_score", "peak_prob"]
    assert r_out.tracks[0]["assay"] == "PRO-seq"


def test_pipeline_run_batch_loads_models_once_and_writes_combined_fw(
    synthetic_bigwig_pair, tmp_path, monkeypatch, dreg_model, rf_model
):
    plus_bw, minus_bw = synthetic_bigwig_pair
    bw_p = BigWigReader(plus_bw)
    bw_m = BigWigReader(minus_bw)
    p_arr = bw_p.read(["chr1"], [0], 100_000, missing=0.0)[0]
    m_arr = bw_m.read(["chr1"], [0], 100_000, missing=0.0)[0]

    fw_path = _write_fw_from_arrays(
        tmp_path / "cohort.fw",
        {"chr1": 100_000},
        [
            {"name": "s1.+", "dtype": "float32", "strand": "+", "sample": "s1", "assay": "PRO-seq"},
            {"name": "s1.-", "dtype": "float32", "strand": "-", "sample": "s1", "assay": "PRO-seq"},
            {"name": "s2.-", "dtype": "float32", "strand": "-", "sample": "s2", "assay": "PRO-seq"},
            {"name": "s2.+", "dtype": "float32", "strand": "+", "sample": "s2", "assay": "PRO-seq"},
            {"name": "decoy", "dtype": "float32", "sample": "s1", "assay": "ATAC-seq"},
        ],
        {"chr1": np.stack([p_arr, m_arr, m_arr, p_arr, p_arr], axis=0)},
        groups=[["s1.+", "s1.-"], ["s2.-", "s2.+"], ["decoy"]],
        genome="hg38",
    )

    load_count = 0
    orig_load = pipeline._load_models

    def counting_load(*args, **kwargs):
        nonlocal load_count
        load_count += 1
        return orig_load(*args, **kwargs)

    monkeypatch.setattr(pipeline, "_load_models", counting_load)

    out_dir = str(tmp_path / "batch_out")
    results = pipeline.run_batch(
        fw_path,
        out_dir,
        select={"assay": "PRO-seq"},
        group_by="sample",
        backend_name="numpy",
        seed=0,
        output_format="fw",
    )

    assert load_count == 1
    assert list(results.keys()) == ["s1", "s2"]
    pd.testing.assert_frame_equal(results["s1"]["peak_bed"], results["s2"]["peak_bed"])

    # Per-sample BEDs exist, no per-sample .bw files, one combined dREG.fw
    assert os.path.exists(os.path.join(out_dir, "s1.dREG.peak.full.bed.gz"))
    assert os.path.exists(os.path.join(out_dir, "s2.dREG.peak.full.bed.gz"))
    assert not os.path.exists(os.path.join(out_dir, "s1.dREG.infp.bw"))

    combined = FigWigReader(os.path.join(out_dir, "dREG.fw"))
    assert combined.genome == "hg38"
    assert [t["name"] for t in combined.tracks] == [
        "s1.infp",
        "s1.peak_score",
        "s1.peak_prob",
        "s2.infp",
        "s2.peak_score",
        "s2.peak_prob",
    ]
    assert list(combined.select(kind="infp_score")) == [0, 3]
    assert list(combined.select(sample="s2")) == [3, 4, 5]
    s1_infp = combined.read(["chr1"], [49_000], 2000, tracks="s1.infp")[0]
    s2_infp = combined.read(["chr1"], [49_000], 2000, tracks="s2.infp")[0]
    np.testing.assert_array_equal(s1_infp, s2_infp)


# ---------------------------------------------------------------------------
# explain: single-sample .fw input/output & batch explain
# ---------------------------------------------------------------------------


def test_explain_figwig_single_and_batch(tmp_path, synthetic_bigwig_pair):
    pytest.importorskip("kernelexplain")
    plus_bw, minus_bw = synthetic_bigwig_pair
    _, svr_path = _make_toy_svr_model(tmp_path)

    loci = pd.DataFrame({"chrom": ["chr1", "chr1"], "center": [49_900, 50_150]})

    fw_single = _bw_pair_to_fw(
        plus_bw,
        minus_bw,
        tmp_path / "explain_in.fw",
        plus_meta={"name": "k562.+", "dtype": "float32", "strand": "+", "cell": "K562"},
        minus_meta={"name": "k562.-", "dtype": "float32", "strand": "-", "cell": "K562"},
        reverse_order=True,
    )

    res_bw = explain.run_explain(
        plus_bw,
        minus_bw,
        loci,
        str(tmp_path / "exp_bw"),
        svr_model_path=svr_path,
        backend_name="cpu",
        check_input=False,
    )
    res_fw = explain.run_explain(
        fw_single,
        None,
        loci,
        str(tmp_path / "exp_fw"),
        svr_model_path=svr_path,
        backend_name="cpu",
        check_input=False,
        output_format="both",
    )

    np.testing.assert_allclose(res_fw["attributions"], res_bw["attributions"], rtol=0, atol=1e-12)
    assert "attr_fw" in res_fw["outputs"]
    r_attr = FigWigReader(res_fw["outputs"]["attr_fw"])
    assert [t["name"] for t in r_attr.tracks] == ["attr.+", "attr.-"]
    assert r_attr.tracks[0]["strand"] == "+"
    assert r_attr.tracks[1]["strand"] == "-"
    assert r_attr.tracks[0]["cell"] == "K562"

    for fw_name, bw_key in (("attr.+", "plus_bw"), ("attr.-", "minus_bw")):
        bw_vals = BigWigReader(res_bw["outputs"][bw_key]).read(
            ["chr1"], [49_000], 2000, missing=0.0
        )[0]
        fw_vals = r_attr.read(["chr1"], [49_000], 2000, tracks=fw_name)[0]
        np.testing.assert_allclose(fw_vals, bw_vals, rtol=0, atol=1e-6)

    # Multi-sample batch explain
    bw_p = BigWigReader(plus_bw)
    bw_m = BigWigReader(minus_bw)
    p_arr = bw_p.read(["chr1"], [0], 100_000, missing=0.0)[0]
    m_arr = bw_m.read(["chr1"], [0], 100_000, missing=0.0)[0]
    fw_cohort = _write_fw_from_arrays(
        tmp_path / "exp_cohort.fw",
        {"chr1": 100_000},
        [
            {"name": "s1.+", "dtype": "float32", "strand": "+", "sample": "s1"},
            {"name": "s1.-", "dtype": "float32", "strand": "-", "sample": "s1"},
            {"name": "s2.+", "dtype": "float32", "strand": "+", "sample": "s2"},
            {"name": "s2.-", "dtype": "float32", "strand": "-", "sample": "s2"},
        ],
        {"chr1": np.stack([p_arr, m_arr, p_arr, m_arr], axis=0)},
        groups=[["s1.+", "s1.-"], ["s2.+", "s2.-"]],
    )

    batch_dir = str(tmp_path / "exp_batch")
    batch_res = explain.run_explain_batch(
        fw_cohort,
        loci,
        batch_dir,
        group_by="sample",
        svr_model_path=svr_path,
        backend_name="cpu",
        check_input=False,
        output_format="fw",
    )
    assert list(batch_res.keys()) == ["s1", "s2"]
    np.testing.assert_allclose(
        batch_res["s1"]["attributions"], res_bw["attributions"], rtol=0, atol=1e-12
    )
    r_batch = FigWigReader(os.path.join(batch_dir, "dREG.attr.fw"))
    assert [t["name"] for t in r_batch.tracks] == [
        "s1.attr.+",
        "s1.attr.-",
        "s2.attr.+",
        "s2.attr.-",
    ]
    assert list(r_batch.select(strand="+")) == [0, 2]
