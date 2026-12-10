"""Pure-Python BGZF + Tabix (.tbi) writer for sorted BED files, using only
Python's standard library (`zlib`, `struct`).

Eliminates the ~76 MB `pysam` (htslib) runtime dependency — which was used
only for `pysam.tabix_index(..., preset="bed")` on the four small peak BED
outputs — and streams directly to `.bed.gz` + `.bed.gz.tbi` in one pass
without writing and re-reading an uncompressed `.bed` file on disk.

Format references:
- BGZF (Blocked GNU Zip Format): SAMv1 specification section 4.1.
- Tabix `.tbi` index: Li (2011) Bioinformatics 27(5):718-719 & htslib `tbx.c`
  (`TBX_UCSC = 0x10000`, 0-based half-open BED intervals, 5-level UCSC
  binning up to 512 Mb, 16 kb linear index, metadata pseudo-bin 37450).
"""

import struct
import zlib

# Maximum uncompressed bytes per BGZF block. 65,280 guarantees that even
# incompressible data stays within the 65,536-byte BGZF BSIZE+1 ceiling.
_BGZF_MAX_BLOCK = 65_280
_BGZF_EOF = (
    b"\x1f\x8b\x08\x04\x00\x00\x00\x00\x00\xff\x06\x00BC\x02\x00\x1b\x00"
    b"\x03\x00\x00\x00\x00\x00\x00\x00\x00\x00"
)

# Tabix constants for BED preset (`pysam.tabix_index(..., preset="bed")`).
_TBI_MAGIC = b"TBI\x01"
_TBX_UCSC = 0x10000
_TBI_MAX_COORD = 1 << 29  # 536,870,912 bp (standard .tbi 5-level bin ceiling)
_TBI_META_BIN = 37_450  # htslib pseudo-bin holding ref [min_voff, max_voff] + count


def _compress_bgzf_block(raw, compresslevel=6):
    """Encodes <= 65,280 raw bytes as a single spec-compliant BGZF block."""
    comp = zlib.compressobj(compresslevel, zlib.DEFLATED, -zlib.MAX_WBITS)
    cdata = comp.compress(raw) + comp.flush()
    bsize = len(cdata) + 25  # 18-byte header + cdata + 8-byte trailer - 1
    if bsize > 65_535:
        raise ValueError(f"BGZF block exceeded 64 KiB limit (BSIZE={bsize})")
    header = struct.pack(
        "<BBBBIBBHBBHH",
        31,   # ID1
        139,  # ID2
        8,    # CM (DEFLATE)
        4,    # FLG (FEXTRA)
        0,    # MTIME
        0,    # XFL
        255,  # OS (unknown)
        6,    # XLEN
        66,   # SI1 ('B')
        67,   # SI2 ('C')
        2,    # SLEN
        bsize,
    )
    trailer = struct.pack("<II", zlib.crc32(raw) & 0xFFFFFFFF, len(raw) & 0xFFFFFFFF)
    return header + cdata + trailer


def _write_bgzf_bytes(path, raw_bytes, compresslevel=6):
    """Writes arbitrary bytes as a complete BGZF-compressed file (used for .tbi)."""
    with open(path, "wb") as f:
        mv = memoryview(raw_bytes)
        for off in range(0, len(mv), _BGZF_MAX_BLOCK):
            f.write(_compress_bgzf_block(mv[off : off + _BGZF_MAX_BLOCK], compresslevel))
        f.write(_BGZF_EOF)


def _reg2bin(beg, end):
    """UCSC/SAMv1 5-level hierarchical bin for 0-based half-open [beg, end)."""
    if end <= beg:
        end = beg + 1
    if beg < 0 or end > _TBI_MAX_COORD:
        raise ValueError(
            f"Tabix .tbi supports coordinates in [0, {_TBI_MAX_COORD}), got [{beg}, {end})"
        )
    end -= 1
    if beg >> 14 == end >> 14:
        return 4681 + (beg >> 14)
    if beg >> 17 == end >> 17:
        return 585 + (beg >> 17)
    if beg >> 20 == end >> 20:
        return 73 + (beg >> 20)
    if beg >> 23 == end >> 23:
        return 9 + (beg >> 23)
    if beg >> 26 == end >> 26:
        return 1 + (beg >> 26)
    return 0


class _BgzfStreamWriter:
    """Streaming BGZF writer tracking exact virtual file offsets
    `(coffset << 16) | uoffset` for Tabix indexing."""

    def __init__(self, fileobj, compresslevel=6):
        self._f = fileobj
        self._level = compresslevel
        self._buf = bytearray()
        self._coffset = 0

    def tell_virtual(self):
        return (self._coffset << 16) | len(self._buf)

    def _flush_block(self):
        if not self._buf:
            return
        block = _compress_bgzf_block(self._buf, self._level)
        self._f.write(block)
        self._coffset += len(block)
        self._buf.clear()

    def write(self, data):
        """Writes `data` bytes and returns `(voff_start, voff_end)`."""
        if len(self._buf) + len(data) > _BGZF_MAX_BLOCK and self._buf:
            self._flush_block()
        voff_start = self.tell_virtual()
        if len(data) <= _BGZF_MAX_BLOCK - len(self._buf):
            self._buf.extend(data)
            if len(self._buf) == _BGZF_MAX_BLOCK:
                self._flush_block()
        else:
            mv = memoryview(data)
            pos = 0
            n = len(mv)
            while pos < n:
                space = _BGZF_MAX_BLOCK - len(self._buf)
                take = min(space, n - pos)
                self._buf.extend(mv[pos : pos + take])
                pos += take
                if len(self._buf) == _BGZF_MAX_BLOCK:
                    self._flush_block()
        voff_end = self.tell_virtual()
        return voff_start, voff_end

    def close(self):
        self._flush_block()
        self._f.write(_BGZF_EOF)
        self._coffset += len(_BGZF_EOF)


class _RefIndex:
    """Accumulates binning and 16 kb linear indices for one chromosome."""

    __slots__ = ("bins", "ioff", "min_voff", "max_voff", "n_records")

    def __init__(self):
        self.bins = {}
        self.ioff = []
        self.min_voff = None
        self.max_voff = 0
        self.n_records = 0

    def add(self, beg, end, voff_beg, voff_end):
        if self.min_voff is None:
            self.min_voff = voff_beg
        self.max_voff = voff_end
        self.n_records += 1

        bid = _reg2bin(beg, end)
        chunks = self.bins.get(bid)
        if chunks is None:
            self.bins[bid] = [[voff_beg, voff_end]]
        else:
            # Merge contiguous or same-BGZF-block chunks (matching htslib's
            # hts_idx_push/finish merging, keeping chunk lists compact).
            prev = chunks[-1]
            if (prev[1] >> 16) == (voff_beg >> 16) or prev[1] == voff_beg:
                prev[1] = voff_end
            else:
                chunks.append([voff_beg, voff_end])

        eff_end = max(end, beg + 1)
        first_intv = beg >> 14
        last_intv = (eff_end - 1) >> 14
        if last_intv >= len(self.ioff):
            self.ioff.extend([None] * (last_intv + 1 - len(self.ioff)))
        for k in range(first_intv, last_intv + 1):
            if self.ioff[k] is None:
                self.ioff[k] = voff_beg

    def serialize(self):
        # Forward-fill empty 16 kb linear-index slots so ioff is monotonically
        # non-decreasing (matching htslib's hts_idx_finish).
        filled_ioff = []
        last = 0
        for v in self.ioff:
            if v is not None:
                last = v
            filled_ioff.append(last)

        parts = []
        include_meta = self.n_records > 0
        n_bin = len(self.bins) + (1 if include_meta else 0)
        parts.append(struct.pack("<I", n_bin))
        for bid in sorted(self.bins):
            chunks = self.bins[bid]
            parts.append(struct.pack("<II", bid, len(chunks)))
            for c_beg, c_end in chunks:
                parts.append(struct.pack("<QQ", c_beg, c_end))
        if include_meta:
            parts.append(
                struct.pack(
                    "<IIQQQQ",
                    _TBI_META_BIN,
                    2,
                    self.min_voff,
                    self.max_voff,
                    self.n_records,
                    0,
                )
            )
        parts.append(struct.pack("<I", len(filled_ioff)))
        if filled_ioff:
            parts.append(struct.pack(f"<{len(filled_ioff)}Q", *filled_ioff))
        return b"".join(parts)


def write_bgzf_bed_and_tabix(df, path, compresslevel=6, chunk_rows=50_000):
    """Writes a sorted BED DataFrame `df` (first 3 columns chrom, start, end;
    start/end already integer) to a BGZF-compressed file at `path` (ending in
    `.bed.gz`) and writes its Tabix `.tbi` index at `path + '.tbi'`.

    Streams formatted text in chunks directly into BGZF blocks while updating
    the Tabix binning and linear indices in a single pass — zero uncompressed
    temporary `.bed` file on disk and no `pysam` dependency. Returns `path`."""
    chrom_col, start_col, end_col = df.columns[0], df.columns[1], df.columns[2]
    chroms = df[chrom_col].to_numpy()
    starts = df[start_col].to_numpy()
    ends = df[end_col].to_numpy()

    ref_order = []
    ref_indices = {}
    prev_chrom = None
    prev_start = -1
    cur_ref = None

    with open(path, "wb") as raw_f:
        writer = _BgzfStreamWriter(raw_f, compresslevel=compresslevel)
        n = len(df)
        for base in range(0, n, chunk_rows):
            stop = min(base + chunk_rows, n)
            text = df.iloc[base:stop].to_csv(
                sep="\t", header=False, index=False, lineterminator="\n"
            )
            lines = text.encode("utf-8").splitlines(keepends=True)
            for offset, line in enumerate(lines):
                idx = base + offset
                chrom = str(chroms[idx])
                beg = int(starts[idx])
                end = int(ends[idx])
                if chrom != prev_chrom:
                    if chrom in ref_indices:
                        raise ValueError(
                            f"BED input is not grouped by chromosome: {chrom!r} "
                            "appeared in multiple non-contiguous blocks"
                        )
                    cur_ref = _RefIndex()
                    ref_order.append(chrom)
                    ref_indices[chrom] = cur_ref
                    prev_chrom = chrom
                    prev_start = beg
                else:
                    if beg < prev_start:
                        raise ValueError(
                            f"BED input is not sorted on {chrom!r}: "
                            f"{beg} < {prev_start}"
                        )
                    prev_start = beg

                voff_beg, voff_end = writer.write(line)
                cur_ref.add(beg, end, voff_beg, voff_end)

        # Ensure the final record's end virtual offset is valid once flushed;
        # writer.close() flushes the final data block + EOF marker.
        writer.close()

    # Build uncompressed .tbi payload and write it BGZF-compressed.
    names_blob = b"".join(c.encode("utf-8") + b"\x00" for c in ref_order)
    tbi_parts = [
        _TBI_MAGIC,
        struct.pack(
            "<8i",
            len(ref_order),  # n_ref
            _TBX_UCSC,       # format (BED, 0-based half-open)
            1,               # col_seq (1-based)
            2,               # col_beg (1-based)
            3,               # col_end (1-based)
            ord("#"),        # meta comment character
            0,               # skip header lines
            len(names_blob), # l_nm
        ),
        names_blob,
    ]
    for chrom in ref_order:
        tbi_parts.append(ref_indices[chrom].serialize())
    tbi_parts.append(struct.pack("<Q", 0))  # n_no_coor
    _write_bgzf_bytes(path + ".tbi", b"".join(tbi_parts), compresslevel=compresslevel)
    return path
