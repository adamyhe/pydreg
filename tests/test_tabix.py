import gzip
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pysam
import pytest

from pydreg import _tabix, io


def test_reg2bin_covers_all_ucsc_bin_levels():
    # Level 5 (16 kb): [0, 16384) -> bin 4681
    assert _tabix._reg2bin(0, 100) == 4681
    assert _tabix._reg2bin(16384, 16400) == 4682
    # Level 4 (128 kb): straddles 16384 boundary -> bin 585
    assert _tabix._reg2bin(16000, 17000) == 585
    # Level 3 (1 Mb): straddles 131072 boundary -> bin 73
    assert _tabix._reg2bin(130000, 132000) == 73
    # Level 2 (8 Mb): straddles 1048576 boundary -> bin 9
    assert _tabix._reg2bin(1_048_000, 1_049_000) == 9
    # Level 1 (64 Mb): straddles 8388608 boundary -> bin 1
    assert _tabix._reg2bin(8_388_000, 8_389_000) == 1
    # Level 0 (512 Mb): straddles 67108864 boundary -> bin 0
    assert _tabix._reg2bin(67_108_000, 67_109_000) == 0


def test_write_bed_gz_matches_pysam_tabix_across_multi_block_random_queries(tmp_path):
    """Cross-validates our pure-Python BGZF + .tbi writer against real
    htslib (`pysam.tabix_index` and `pysam.TabixFile`) on a multi-megabyte,
    multi-BGZF-block, multi-chromosome BED with varied interval widths
    spanning every UCSC bin level."""
    rng = np.random.default_rng(42)
    rows = []
    chroms = ["chr1", "chr10", "chr2", "chr3", "chrX", "chrM"]
    for chrom in chroms:
        # 2,500 rows per chrom -> 15,000 rows total (~700 KB raw -> >10 BGZF blocks)
        starts = np.sort(rng.integers(0, 100_000_000, size=2500))
        # Mix of 1 bp, typical peaks (100-5000 bp), and wide intervals straddling bins
        widths = rng.choice([1, 50, 400, 3000, 25_000, 200_000, 2_000_000], size=2500)
        ends = np.minimum(starts + widths, _tabix._TBI_MAX_COORD - 1)
        scores = np.round(rng.uniform(-0.2, 1.5, size=2500), 6)
        probs = np.round(rng.uniform(0.0, 1.0, size=2500), 6)
        for s, e, sc, pr in zip(starts, ends, scores, probs):
            rows.append((chrom, int(s), int(e), float(sc), float(pr)))

    df = pd.DataFrame(rows, columns=["chr", "start", "end", "score", "prob"])

    ours_path = str(tmp_path / "ours.bed.gz")
    io.write_bed_gz(df, ours_path)

    # Build reference with real htslib via pysam.tabix_index
    ref_sorted = df.sort_values(["chr", "start"], kind="stable")
    ref_plain = str(tmp_path / "ref.bed")
    ref_sorted.to_csv(ref_plain, sep="\t", header=False, index=False, lineterminator="\n")
    ref_path = pysam.tabix_index(ref_plain, preset="bed", force=True)

    # 1. Exact byte-for-byte decompressed BED content
    with gzip.open(ours_path, "rb") as f_ours, gzip.open(ref_path, "rb") as f_ref:
        assert f_ours.read() == f_ref.read()

    # 2. Confirm multiple BGZF blocks were actually exercised
    assert os.path.getsize(ours_path) > 100_000

    # 3. Cross-validate htslib TabixFile queries across 200 random + boundary windows
    tbx_ours = pysam.TabixFile(ours_path)
    tbx_ref = pysam.TabixFile(ref_path)
    assert list(tbx_ours.contigs) == list(tbx_ref.contigs)

    # Whole-chromosome queries
    for chrom in tbx_ref.contigs:
        assert list(tbx_ours.fetch(chrom)) == list(tbx_ref.fetch(chrom))

    # 200 random interval queries (narrow, medium, wide, empty regions)
    for _ in range(200):
        chrom = str(rng.choice(chroms))
        lo = int(rng.integers(0, 100_000_000))
        span = int(rng.choice([1, 100, 10_000, 100_000, 5_000_000]))
        hi = lo + span
        assert list(tbx_ours.fetch(chrom, lo, hi)) == list(tbx_ref.fetch(chrom, lo, hi))

    tbx_ours.close()
    tbx_ref.close()


def test_write_bed_gz_handles_empty_and_single_row_frames(tmp_path):
    # Empty DataFrame
    empty_df = pd.DataFrame(columns=["chr", "start", "end", "score"])
    empty_path = str(tmp_path / "empty.bed.gz")
    io.write_bed_gz(empty_df, empty_path)
    assert os.path.exists(empty_path) and os.path.exists(empty_path + ".tbi")
    with gzip.open(empty_path, "rb") as f:
        assert f.read() == b""
    with pysam.TabixFile(empty_path) as tbx:
        assert list(tbx.contigs) == []

    # Single-row DataFrame
    one_df = pd.DataFrame(
        {"chr": ["chr1"], "start": [16380], "end": [16390], "score": [0.75]}
    )
    one_path = str(tmp_path / "one.bed.gz")
    io.write_bed_gz(one_df, one_path)
    with pysam.TabixFile(one_path) as tbx:
        assert list(tbx.contigs) == ["chr1"]
        assert list(tbx.fetch("chr1", 16380, 16390)) == ["chr1\t16380\t16390\t0.75"]
        assert list(tbx.fetch("chr1", 0, 100)) == []


def test_write_bgzf_bed_and_tabix_rejects_unsorted_and_out_of_range(tmp_path):
    unsorted = pd.DataFrame(
        {"chr": ["chr1", "chr1"], "start": [200, 100], "end": [250, 150]}
    )
    with pytest.raises(ValueError, match="not sorted"):
        _tabix.write_bgzf_bed_and_tabix(unsorted, str(tmp_path / "u.bed.gz"))

    non_contig = pd.DataFrame(
        {"chr": ["chr1", "chr2", "chr1"], "start": [10, 10, 20], "end": [20, 20, 30]}
    )
    with pytest.raises(ValueError, match="not grouped by chromosome"):
        _tabix.write_bgzf_bed_and_tabix(non_contig, str(tmp_path / "nc.bed.gz"))

    too_big = pd.DataFrame(
        {"chr": ["chr1"], "start": [_tabix._TBI_MAX_COORD], "end": [_tabix._TBI_MAX_COORD + 10]}
    )
    with pytest.raises(ValueError, match="536870912"):
        _tabix.write_bgzf_bed_and_tabix(too_big, str(tmp_path / "big.bed.gz"))


def test_write_bed_gz_does_not_import_pysam_at_runtime(tmp_path):
    out_path = str(tmp_path / "nopysam.bed.gz")
    code = (
        "import sys, pandas as pd\n"
        "sys.modules['pysam'] = None\n"
        "from pydreg import io\n"
        "df = pd.DataFrame({'chr': ['chr1', 'chr1'], 'start': [500, 100], "
        "'end': [600, 200], 'score': [0.8, 0.9]})\n"
        f"io.write_bed_gz(df, {out_path!r})\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True)

    # Validate the pysam-free output with real pysam.TabixFile.
    with pysam.TabixFile(out_path) as tbx:
        assert list(tbx.fetch("chr1", 0, 1000)) == [
            "chr1\t100\t200\t0.9",
            "chr1\t500\t600\t0.8",
        ]
