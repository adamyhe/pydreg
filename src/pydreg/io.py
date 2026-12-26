"""bigWig and figwig (.fw) read helpers, track resolution/pairing, input
validation, plus BED/tabix/bigWig/figwig output writers.

For bigWig inputs, plus and minus strands are two separate `BigWigReader`
instances read concurrently on two threads. For figwig (.fw) inputs, both
strands typically live in one `FigWigReader` (often sharing compressed chunks
in the same group), so paired read helpers (`windowed_sum_pair`,
`fetch_raw_pair`) issue a single two-track `FigWigReader.read()` call to
avoid decompressing shared chunks twice.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import logging
import os

import numba
import numpy as np
from figwig import BigWigReader, BigWigWriter, FigWigReader, FigWigWriter

from ._numba_guard import parallel_guard
from ._tabix import write_bgzf_bed_and_tabix

logger = logging.getLogger(__name__)

_N_JOBS = 1

_FIGWIG_MAGIC = b"FIGW"
_BIGWIG_MAGICS = (b"\x26\xfc\x8f\x88", b"\x88\x8f\xfc\x26")
_FIGWIG_EXTENSIONS = (".fw", ".figwig")
_BIGWIG_EXTENSIONS = (".bw", ".bigwig")

_RESERVED_TRACK_KEYS = frozenset({"name", "dtype", "group", "strand"})

_PLUS_STRAND_VALUES = frozenset({"+", "plus", "fwd", "forward", "pos"})
_MINUS_STRAND_VALUES = frozenset({"-", "minus", "rev", "reverse", "neg"})

# Exact bare track names (no stem prefix) recognized when a 2-track file has
# no `strand` metadata (e.g. `figwig bw2fw plus.bw minus.bw -o sample.fw`).
_BARE_STRAND_PAIRS = (
    ("plus", "minus"),
    ("forward", "reverse"),
    ("fwd", "rev"),
    ("pos", "neg"),
    ("pl", "mn"),
    ("+", "-"),
)

# Strict complementary suffix pairs (ordered longest-first so `.plus` matches
# before `.+`). Two tracks only pair by name when they have the EXACT same
# stem and complementary suffixes from the same pair.
_STRAND_SUFFIX_PAIRS = (
    (".plus", ".minus"),
    ("_plus", "_minus"),
    ("-plus", "-minus"),
    (".forward", ".reverse"),
    ("_forward", "_reverse"),
    ("-forward", "-reverse"),
    (".fwd", ".rev"),
    ("_fwd", "_rev"),
    ("-fwd", "-rev"),
    (".pos", ".neg"),
    ("_pos", "_neg"),
    ("-pos", "-neg"),
    (".pl", ".mn"),
    ("_pl", "_mn"),
    ("-pl", "-mn"),
    (".+", ".-"),
    ("_+", "_-"),
    ("+", "-"),
)

OUTPUT_FORMATS = ("bw", "fw", "both")


def set_reader_threads(n):
    """Sets the thread count for figwig's internal block decompression,
    used by windowed_sum and fetch_raw. Called once from pipeline.run
    so that figwig's I/O parallelism honors the same --cores value as
    every other parallel stage."""
    global _N_JOBS
    _N_JOBS = n


def validate_output_format(output_format):
    """Validate `--output-format` / `output_format` ('bw', 'fw', or 'both')."""
    if output_format not in OUTPUT_FORMATS:
        raise ValueError(
            f"unknown output_format {output_format!r}, expected one of "
            f"{list(OUTPUT_FORMATS)}"
        )
    return output_format


def _read_magic(path):
    try:
        with open(path, "rb") as fh:
            return fh.read(4)
    except OSError:
        return b""


def is_figwig_path(path):
    """True if `path` is a figwig file (by 4-byte `FIGW` magic when the file
    exists on disk, falling back to `.fw`/`.figwig` extension case-insensitively
    when it does not exist yet), or an already-open `FigWigReader`/
    `FigWigTrackReader`."""
    if isinstance(path, (FigWigReader, FigWigTrackReader)):
        return True
    if not isinstance(path, (str, os.PathLike)):
        return False
    p = os.fspath(path)
    if os.path.isfile(p):
        return _read_magic(p) == _FIGWIG_MAGIC
    return p.lower().endswith(_FIGWIG_EXTENSIONS)


def is_bigwig_path(path):
    """True if `path` is a bigWig file (by 4-byte magic when the file exists
    on disk, falling back to `.bw`/`.bigwig` extension case-insensitively), or
    an already-open `BigWigReader`."""
    if isinstance(path, BigWigReader):
        return True
    if not isinstance(path, (str, os.PathLike)):
        return False
    p = os.fspath(path)
    if os.path.isfile(p):
        return _read_magic(p) in _BIGWIG_MAGICS
    return p.lower().endswith(_BIGWIG_EXTENSIONS)


def _clean_nans(arr, missing=0.0):
    """Replace NaN values in a float array with `missing` while preserving
    infinities (unlike np.nan_to_num, which clamps infinities). No-op for
    integer arrays or NaN-free float arrays."""
    if arr.dtype.kind == "f" and np.isnan(arr).any():
        arr = np.array(arr, copy=True)
        arr[np.isnan(arr)] = missing
    return arr


class FigWigTrackReader:
    """Single-track view over a shared `FigWigReader`, presenting the same
    `.chrom_sizes` and `.read(chroms, starts, width, ...)` interface as
    `BigWigReader` while exposing the underlying `reader` and `track_id` so
    paired read helpers can read both strands in a single chunk pass."""

    def __init__(self, reader, track_id):
        if not isinstance(reader, FigWigReader):
            raise TypeError(
                f"reader must be a FigWigReader, not {type(reader).__name__}"
            )
        track_id = int(track_id)
        if not 0 <= track_id < len(reader.tracks):
            raise ValueError(
                f"track_id {track_id} out of range for {reader.path} "
                f"({len(reader.tracks)} tracks)"
            )
        self.reader = reader
        self.track_id = track_id
        self.track_meta = dict(reader.tracks[track_id])
        self.track_name = self.track_meta["name"]
        self.stats = reader.stats[track_id]
        self.dtype = np.dtype(self.track_meta["dtype"])
        self.is_float = self.dtype.kind == "f"
        self.chrom_sizes = reader.chrom_sizes
        self.path = reader.path
        self.label = f"{reader.path}::{self.track_name}"

    def read(self, chroms, starts, width, *, missing=0.0, n_jobs=1, dtype=None):
        arr = self.reader.read(
            chroms,
            starts,
            width,
            tracks=self.track_id,
            dtype=dtype,
            n_jobs=n_jobs,
        )
        if self.is_float:
            arr = _clean_nans(arr, missing=missing)
        return arr

    def __repr__(self):
        return (
            f"FigWigTrackReader(path={self.path!r}, track={self.track_name!r}, "
            f"dtype={self.dtype.name!r})"
        )


@dataclass(frozen=True)
class StrandPair:
    """A resolved `(plus, minus)` pair of strand-specific signal readers,
    from either two bigWigs or two tracks of a figwig file."""

    plus: object
    minus: object
    plus_label: str
    minus_label: str
    sample: str | None = None
    metadata: dict = field(default_factory=dict)

    @property
    def chrom_sizes(self):
        return self.plus.chrom_sizes

    @property
    def genome(self):
        reader = getattr(self.plus, "reader", None)
        return getattr(reader, "genome", None)


def _as_single_track_reader(bw):
    """Normalize a single-track `FigWigReader(path, tracks=...)` into a
    `FigWigTrackReader`; pass everything else through unchanged."""
    if isinstance(bw, FigWigReader):
        if len(bw.tracks) != 1:
            raise ValueError(
                f"FigWigReader for {bw.path!r} holds {len(bw.tracks)} tracks; "
                f"resolve a strand pair with io.resolve_figwig_pair() or scope "
                f"the reader to one track via FigWigReader(path, tracks=...)."
            )
        return FigWigTrackReader(bw, 0)
    return bw


def _shared_figwig_reader(bw_plus, bw_minus):
    """Returns `(reader, plus_id, minus_id)` when `bw_plus` and `bw_minus`
    are `FigWigTrackReader` views on the exact same `FigWigReader`, else
    `None`."""
    if (
        isinstance(bw_plus, FigWigTrackReader)
        and isinstance(bw_minus, FigWigTrackReader)
        and bw_plus.reader is bw_minus.reader
    ):
        return bw_plus.reader, bw_plus.track_id, bw_minus.track_id
    return None


def parse_select_args(items):
    """Parse CLI `--select KEY=VALUE ...` items into a dict."""
    if not items:
        return None
    if isinstance(items, dict):
        return dict(items)
    attrs = {}
    for item in items:
        if "=" not in item:
            raise ValueError(
                f"--select expects KEY=VALUE pairs, got {item!r}"
            )
        key, value = item.split("=", 1)
        if not key:
            raise ValueError(
                f"--select key must be non-empty in {item!r}"
            )
        if key in attrs:
            raise ValueError(
                f"duplicate --select key {key!r}"
            )
        attrs[key] = value
    return attrs


def _format_track_table(reader, indices=None, max_rows=20):
    """Compact tab-aligned summary of a figwig file's tracks for actionable
    error messages."""
    if indices is None:
        indices = list(range(len(reader.tracks)))
    extra_keys = []
    for i in indices:
        for k in reader.tracks[i]:
            if k not in ("name", "dtype", "group") and k not in extra_keys:
                extra_keys.append(k)
    headers = ["idx", "name", "dtype"] + extra_keys
    lines = ["  " + "\t".join(headers)]
    for i in indices[:max_rows]:
        tr = reader.tracks[i]
        row = [str(i), tr["name"], tr["dtype"]] + [
            "" if k not in tr else str(tr[k]) for k in extra_keys
        ]
        lines.append("  " + "\t".join(row))
    if len(indices) > max_rows:
        lines.append(f"  ... ({len(indices)} tracks total)")
    return "\n".join(lines)


def _attr_matches(track_val, query_val):
    if track_val == query_val:
        return True
    if isinstance(query_val, str) and not isinstance(track_val, str):
        if isinstance(track_val, bool):
            return query_val.lower() == ("true" if track_val else "false")
        if isinstance(track_val, (int, float)):
            return str(track_val) == query_val
    return False


def _filter_tracks(reader, select):
    """Return indices of tracks in `reader` matching all `select` attributes."""
    if not select:
        return list(range(len(reader.tracks)))
    known = set()
    for tr in reader.tracks:
        known.update(tr)
    for key in select:
        if key not in known:
            raise ValueError(
                f"no track in {reader.path!r} has attribute {key!r}; "
                f"available keys: {sorted(known)}.\n"
                f"Tracks:\n{_format_track_table(reader)}"
            )
    matched = [
        i
        for i, tr in enumerate(reader.tracks)
        if all(key in tr and _attr_matches(tr[key], val) for key, val in select.items())
    ]
    if not matched:
        criteria = " ".join(f"{k}={v}" for k, v in select.items())
        raise ValueError(
            f"no tracks in {reader.path!r} match --select {criteria}.\n"
            f"Tracks:\n{_format_track_table(reader)}"
        )
    return matched


def _parse_strand_attr(track):
    """Inspect a track's `'strand'` attribute.

    Returns:
      - `'+'` or `'-'` for recognized strand values,
      - `None` if `'strand'` is absent, `None`, or empty string,
      - `('invalid', raw_val)` if `'strand'` is present with an unrecognized
        value (e.g. `'unstranded'` or `'.'`).
    """
    if "strand" not in track:
        return None
    raw = track["strand"]
    if raw is None or (isinstance(raw, str) and raw.strip() == ""):
        return None
    if isinstance(raw, str):
        norm = raw.strip().lower()
        if norm in _PLUS_STRAND_VALUES:
            return "+"
        if norm in _MINUS_STRAND_VALUES:
            return "-"
    return ("invalid", raw)


def _split_strand_suffix(name):
    """Attempt to split `name` into `(stem, strand, pair_key)` using strict
    complementary naming conventions. Returns `None` if no known suffix or
    bare strand name matches."""
    lower = name.lower()
    for idx, (p_bare, m_bare) in enumerate(_BARE_STRAND_PAIRS):
        if lower == p_bare:
            return ("", "+", ("bare", idx))
        if lower == m_bare:
            return ("", "-", ("bare", idx))
    for idx, (p_suf, m_suf) in enumerate(_STRAND_SUFFIX_PAIRS):
        if lower.endswith(p_suf) and len(name) > len(p_suf):
            return (name[: -len(p_suf)], "+", ("suffix", idx))
        if lower.endswith(m_suf) and len(name) > len(m_suf):
            return (name[: -len(m_suf)], "-", ("suffix", idx))
    return None


def _shared_metadata(track_a, track_b):
    """Attributes shared identically by both tracks (excluding reserved keys
    name/dtype/group/strand)."""
    return {
        k: v
        for k, v in track_a.items()
        if k not in _RESERVED_TRACK_KEYS and k in track_b and track_b[k] == v
    }


def _resolve_track_ref(reader, ref, *, role, allow_int_index=True):
    """Resolve a track name (or integer index when `allow_int_index=True`)
    against `reader.tracks`."""
    if isinstance(ref, (int, np.integer)) and not isinstance(ref, bool):
        if not allow_int_index:
            raise TypeError(
                f"{role}_track must be a track name string, got {ref!r}"
            )
        idx = int(ref)
        if not 0 <= idx < len(reader.tracks):
            raise ValueError(
                f"{role}_track index {idx} out of range for {reader.path!r} "
                f"({len(reader.tracks)} tracks).\n"
                f"Tracks:\n{_format_track_table(reader)}"
            )
        return idx
    if isinstance(ref, str):
        for i, tr in enumerate(reader.tracks):
            if tr["name"] == ref:
                return i
        raise ValueError(
            f"{role}_track {ref!r} not found in {reader.path!r}.\n"
            f"Tracks:\n{_format_track_table(reader)}"
        )
    raise TypeError(
        f"{role}_track must be a track name"
        f"{' or integer index' if allow_int_index else ''}, "
        f"got {type(ref).__name__}"
    )


def _resolve_two_tracks(reader, idx_a, idx_b, *, context=""):
    """Resolve an unordered pair of track indices `(idx_a, idx_b)` into
    `(plus_id, minus_id)` using:
      1. `strand` metadata (must be cleanly one `'+'` and one `'-'`), else
      2. Strict same-stem + complementary-suffix match on track names, emitting
         a WARNING when inferred from names without `strand` metadata.
    Never infers by track order."""
    tr_a = reader.tracks[idx_a]
    tr_b = reader.tracks[idx_b]
    sa = _parse_strand_attr(tr_a)
    sb = _parse_strand_attr(tr_b)

    ctx = f" ({context})" if context else ""
    if sa is not None or sb is not None:
        if sa == "+" and sb == "-":
            return idx_a, idx_b
        if sa == "-" and sb == "+":
            return idx_b, idx_a
        raise ValueError(
            f"cannot resolve plus/minus strands in {reader.path!r}{ctx}: "
            f"track {tr_a['name']!r} has strand={tr_a.get('strand')!r} and "
            f"track {tr_b['name']!r} has strand={tr_b.get('strand')!r}. "
            f"Expected one '+' and one '-'. Pass --plus-track/--minus-track "
            f"to select tracks explicitly.\n"
            f"Tracks:\n{_format_track_table(reader, [idx_a, idx_b])}"
        )

    pa = _split_strand_suffix(tr_a["name"])
    pb = _split_strand_suffix(tr_b["name"])
    if (
        pa is not None
        and pb is not None
        and pa[0] == pb[0]
        and pa[2] == pb[2]
        and {pa[1], pb[1]} == {"+", "-"}
    ):
        plus_id, minus_id = (idx_a, idx_b) if pa[1] == "+" else (idx_b, idx_a)
        logger.warning(
            "figwig %s%s has no 'strand' metadata; inferred plus=%r and "
            "minus=%r from track names. Pass --plus-track/--minus-track or "
            "add 'strand' metadata to silence this warning.",
            reader.path,
            ctx,
            reader.tracks[plus_id]["name"],
            reader.tracks[minus_id]["name"],
        )
        return plus_id, minus_id

    raise ValueError(
        f"cannot unambiguously determine plus/minus strands for tracks "
        f"{tr_a['name']!r} and {tr_b['name']!r} in {reader.path!r}{ctx}: "
        f"neither has 'strand' metadata and their names do not share a stem "
        f"with complementary strand suffixes (e.g. .+/.-, _plus/_minus). "
        f"Pass --plus-track and --minus-track explicitly.\n"
        f"Tracks:\n{_format_track_table(reader, [idx_a, idx_b])}"
    )


def _derive_stem_from_pair(plus_name, minus_name):
    pa = _split_strand_suffix(plus_name)
    pb = _split_strand_suffix(minus_name)
    if pa is not None and pb is not None and pa[0] == pb[0] and pa[0]:
        return pa[0]
    return None


def _validate_sample_names(pairs):
    seen = set()
    for pair in pairs:
        name = pair.sample
        if not name or not isinstance(name, str):
            raise ValueError(f"derived empty sample name for {pair.plus_label}")
        if (
            "/" in name
            or "\\" in name
            or "\x00" in name
            or name in (".", "..")
            or ".." in name
        ):
            raise ValueError(
                f"derived sample name {name!r} is not filesystem-safe "
                f"(contains path separators or '..')"
            )
        if name in seen:
            raise ValueError(
                f"duplicate sample name {name!r} derived during batch pairing; "
                f"use --group-by with metadata keys that uniquely identify each sample"
            )
        seen.add(name)


def resolve_figwig_pair(
    reader_or_path,
    *,
    plus_track=None,
    minus_track=None,
    select=None,
    allow_int_index=True,
):
    """Resolve a single `(plus, minus)` `StrandPair` from a figwig file.

    Precedence (fail-closed, never infers by track order):
      1. Explicit `plus_track` and `minus_track` (both required if either is
         given; cannot be combined with `select`). Contradictory `strand`
         metadata (e.g. `strand='-'` assigned to `plus_track`) raises
         `ValueError`.
      2. Optional `select` metadata filter, requiring exactly 2 matching
         tracks; resolved by `strand` metadata (`+`/`-`), or falling back to
         strict same-stem + complementary-suffix matching with a warning.
    """
    reader = (
        reader_or_path
        if isinstance(reader_or_path, FigWigReader)
        else FigWigReader(reader_or_path)
    )
    select_dict = parse_select_args(select) if select is not None else None

    if (plus_track is None) != (minus_track is None):
        raise ValueError(
            "must specify both --plus-track and --minus-track, or neither"
        )

    if plus_track is not None:
        if select_dict:
            raise ValueError(
                "cannot combine --select with --plus-track/--minus-track"
            )
        plus_id = _resolve_track_ref(
            reader, plus_track, role="plus", allow_int_index=allow_int_index
        )
        minus_id = _resolve_track_ref(
            reader, minus_track, role="minus", allow_int_index=allow_int_index
        )
        if plus_id == minus_id:
            raise ValueError(
                f"plus_track and minus_track resolve to the same track "
                f"{reader.tracks[plus_id]['name']!r} in {reader.path!r}"
            )
        sp = _parse_strand_attr(reader.tracks[plus_id])
        sm = _parse_strand_attr(reader.tracks[minus_id])
        if sp == "-":
            raise ValueError(
                f"plus_track {reader.tracks[plus_id]['name']!r} in {reader.path!r} "
                f"has contradictory metadata strand={reader.tracks[plus_id].get('strand')!r}"
            )
        if sm == "+":
            raise ValueError(
                f"minus_track {reader.tracks[minus_id]['name']!r} in {reader.path!r} "
                f"has contradictory metadata strand={reader.tracks[minus_id].get('strand')!r}"
            )
    else:
        candidates = _filter_tracks(reader, select_dict)
        if len(candidates) != 2:
            hint = (
                "Pass --select KEY=VALUE to narrow to one sample, "
                "--plus-track/--minus-track to pick two tracks explicitly, "
                "or --all-samples / --group-by KEY to run batch mode."
                if len(candidates) > 2
                else "dREG requires both a plus-strand and a minus-strand track."
            )
            raise ValueError(
                f"expected exactly 2 candidate tracks in {reader.path!r}, "
                f"found {len(candidates)}. {hint}\n"
                f"Candidate tracks:\n{_format_track_table(reader, candidates)}"
            )
        plus_id, minus_id = _resolve_two_tracks(
            reader, candidates[0], candidates[1]
        )

    plus_tr = FigWigTrackReader(reader, plus_id)
    minus_tr = FigWigTrackReader(reader, minus_id)
    meta = _shared_metadata(plus_tr.track_meta, minus_tr.track_meta)
    sample = _derive_stem_from_pair(plus_tr.track_name, minus_tr.track_name)
    logger.info(
        "resolved figwig pair from %s: plus=%r (idx=%d, dtype=%s), "
        "minus=%r (idx=%d, dtype=%s)",
        reader.path,
        plus_tr.track_name,
        plus_tr.track_id,
        plus_tr.dtype.name,
        minus_tr.track_name,
        minus_tr.track_id,
        minus_tr.dtype.name,
    )
    return StrandPair(
        plus=plus_tr,
        minus=minus_tr,
        plus_label=plus_tr.label,
        minus_label=minus_tr.label,
        sample=sample,
        metadata=meta,
    )


def resolve_figwig_pairs(reader_or_path, *, select=None, group_by=None):
    """Resolve all `(plus, minus)` `StrandPair`s from a multi-sample figwig
    file for batch execution. Validates every pair up front before any model
    loading or scoring runs.

    - With `group_by` (one or more metadata attribute names): partitions the
      `select`-filtered tracks by those attributes; every group must have
      exactly 2 tracks resolving to one plus and one minus.
    - Without `group_by` (`--all-samples`): pairs tracks by shared name stem +
      complementary strand suffix (cross-checking `strand` metadata if present,
      and warning if `strand` metadata is absent). Every candidate track must
      pair cleanly with no orphans or duplicates.
    """
    reader = (
        reader_or_path
        if isinstance(reader_or_path, FigWigReader)
        else FigWigReader(reader_or_path)
    )
    select_dict = parse_select_args(select) if select is not None else None
    candidates = _filter_tracks(reader, select_dict)

    if group_by is not None:
        keys = [group_by] if isinstance(group_by, str) else list(group_by)
        if not keys:
            raise ValueError("group_by must name at least one metadata key")
        groups = {}
        for idx in candidates:
            tr = reader.tracks[idx]
            missing = [k for k in keys if k not in tr]
            if missing:
                raise ValueError(
                    f"track {tr['name']!r} in {reader.path!r} is missing "
                    f"--group-by key(s) {missing}.\n"
                    f"Candidate tracks:\n{_format_track_table(reader, candidates)}"
                )
            key_tuple = tuple(tr[k] for k in keys)
            groups.setdefault(key_tuple, []).append(idx)

        pairs = []
        for key_tuple, idxs in groups.items():
            sample_name = "_".join(str(v) for v in key_tuple)
            if len(idxs) != 2:
                raise ValueError(
                    f"group {dict(zip(keys, key_tuple))!r} in {reader.path!r} "
                    f"has {len(idxs)} tracks (expected 2: one plus and one minus).\n"
                    f"Tracks in group:\n{_format_track_table(reader, idxs)}"
                )
            plus_id, minus_id = _resolve_two_tracks(
                reader, idxs[0], idxs[1], context=f"group {sample_name}"
            )
            plus_tr = FigWigTrackReader(reader, plus_id)
            minus_tr = FigWigTrackReader(reader, minus_id)
            pairs.append(
                StrandPair(
                    plus=plus_tr,
                    minus=minus_tr,
                    plus_label=plus_tr.label,
                    minus_label=minus_tr.label,
                    sample=sample_name,
                    metadata=_shared_metadata(plus_tr.track_meta, minus_tr.track_meta),
                )
            )
        _validate_sample_names(pairs)
        return pairs

    # --all-samples without --group-by: pair by stem + complementary suffix.
    by_stem = {}
    unpaired_names = []
    for idx in candidates:
        tr = reader.tracks[idx]
        parsed = _split_strand_suffix(tr["name"])
        if parsed is None:
            unpaired_names.append(tr["name"])
            continue
        stem, suf_strand, pair_key = parsed
        meta_strand = _parse_strand_attr(tr)
        if meta_strand in ("+", "-") and meta_strand != suf_strand:
            raise ValueError(
                f"track {tr['name']!r} in {reader.path!r} has contradictory "
                f"strand metadata {tr.get('strand')!r} vs name suffix "
                f"({suf_strand!r})"
            )
        if isinstance(meta_strand, tuple):
            raise ValueError(
                f"track {tr['name']!r} in {reader.path!r} has unrecognized "
                f"strand metadata {tr.get('strand')!r}"
            )
        by_stem.setdefault(stem, []).append((idx, suf_strand, pair_key, meta_strand))

    if unpaired_names:
        raise ValueError(
            f"cannot auto-pair all tracks in {reader.path!r}: track(s) "
            f"{unpaired_names[:5]} do not have a recognized strand suffix. "
            f"Use --group-by KEY or --select KEY=VALUE.\n"
            f"Candidate tracks:\n{_format_track_table(reader, candidates)}"
        )

    pairs = []
    fallback_base = os.path.splitext(os.path.basename(reader.path))[0] or "sample"
    for stem, entries in by_stem.items():
        if len(entries) != 2:
            idxs = [e[0] for e in entries]
            raise ValueError(
                f"cannot auto-pair stem {stem!r} in {reader.path!r}: found "
                f"{len(entries)} track(s), expected 2 (one plus and one minus).\n"
                f"Tracks:\n{_format_track_table(reader, idxs)}"
            )
        (idx_a, _, _, _), (idx_b, _, _, _) = entries
        sample_name = stem if stem else fallback_base
        plus_id, minus_id = _resolve_two_tracks(
            reader, idx_a, idx_b, context=f"sample {sample_name}"
        )
        plus_tr = FigWigTrackReader(reader, plus_id)
        minus_tr = FigWigTrackReader(reader, minus_id)
        pairs.append(
            StrandPair(
                plus=plus_tr,
                minus=minus_tr,
                plus_label=plus_tr.label,
                minus_label=minus_tr.label,
                sample=sample_name,
                metadata=_shared_metadata(plus_tr.track_meta, minus_tr.track_meta),
            )
        )

    _validate_sample_names(pairs)
    return pairs


def open_signal_pair(
    plus_input,
    minus_input=None,
    *,
    plus_track=None,
    minus_track=None,
    select=None,
    allow_int_index=True,
):
    """Open either a single figwig file (when `minus_input is None`) or a
    `(plus, minus)` pair of bigWigs / pre-opened readers, returning a
    `StrandPair`."""
    if isinstance(plus_input, StrandPair):
        if minus_input is not None:
            raise ValueError("minus_input must be None when passing a StrandPair")
        return plus_input

    if minus_input is None:
        if not is_figwig_path(plus_input):
            if is_bigwig_path(plus_input):
                raise ValueError(
                    f"{plus_input!r} is a bigWig file, not a figwig (.fw) file; "
                    f"bigWig input requires both plus and minus files."
                )
            raise ValueError(
                f"single-file input {plus_input!r} is not a figwig (.fw) file; "
                f"pass both plus_bw and minus_bw for bigWig input."
            )
        return resolve_figwig_pair(
            plus_input,
            plus_track=plus_track,
            minus_track=minus_track,
            select=select,
            allow_int_index=allow_int_index,
        )

    if plus_track is not None or minus_track is not None or select is not None:
        raise ValueError(
            "--plus-track, --minus-track, and --select are only valid for "
            "figwig (.fw) input, not a two-file bigWig pair."
        )

    if isinstance(plus_input, (str, os.PathLike)):
        if is_figwig_path(plus_input):
            raise ValueError(
                f"{plus_input!r} is a figwig (.fw) file; pass a single figwig "
                f"path (without a second signal file) and use --plus-track/"
                f"--minus-track or --select if it holds more than 2 tracks."
            )
        bw_plus = BigWigReader(plus_input)
        plus_label = os.fspath(plus_input)
    else:
        bw_plus = _as_single_track_reader(plus_input)
        plus_label = getattr(bw_plus, "label", getattr(bw_plus, "path", "plus"))

    if isinstance(minus_input, (str, os.PathLike)):
        if is_figwig_path(minus_input):
            raise ValueError(
                f"{minus_input!r} is a figwig (.fw) file; pass a single figwig "
                f"path (without a second signal file) and use --plus-track/"
                f"--minus-track or --select if it holds more than 2 tracks."
            )
        bw_minus = BigWigReader(minus_input)
        minus_label = os.fspath(minus_input)
    else:
        bw_minus = _as_single_track_reader(minus_input)
        minus_label = getattr(bw_minus, "label", getattr(bw_minus, "path", "minus"))

    return StrandPair(
        plus=bw_plus,
        minus=bw_minus,
        plus_label=plus_label,
        minus_label=minus_label,
    )


_WINDOWED_SUM_CHUNK_BP = 5_000_000


@numba.njit(cache=True, parallel=True)
def _sum_tiles_numba(raw, window, out, out_offset):
    """Sums each non-overlapping `window`-bp tile of `raw` (typically float32
    from figwig) directly into float64 `out[out_offset:]` in one parallel
    pass, avoiding a 40 MB float64 cast copy per 5M-bp chunk."""
    n_bins = raw.shape[0] // window
    for i in numba.prange(n_bins):
        s = 0.0
        base = i * window
        for j in range(window):
            s += np.float64(raw[base + j])
        out[out_offset + i] = s


def windowed_sum(bw, chrom, phase, window, chrom_size):
    """Exact literal sum of bw's signal in non-overlapping `window`-bp tiles
    starting at `phase`, tiling `[phase, phase + n_bins*window)`. Any trailing
    partial tile (narrower than `window`) at the chromosome end is dropped,
    matching get_informative_positions.R's assumed behavior (see
    docs/PLANNING.md). Returns an empty array if no full tile fits.

    Reads in chunks to bound transient memory: figwig returns raw
    base-resolution float32 values (no server-side binning like pybigtools
    had), and _sum_tiles_numba widens and reduces directly into the float64
    output buffer in one parallel pass without an intermediate float64 cast,
    capping transient memory at ~20 MB per call regardless of chromosome
    size."""
    bw = _as_single_track_reader(bw)
    n_bins = (chrom_size - phase) // window
    if n_bins <= 0:
        return np.zeros(0)

    if isinstance(bw, FigWigTrackReader):
        width = n_bins * window
        sums = bw.reader.read(
            [chrom],
            [phase],
            width,
            tracks=bw.track_id,
            bins=window,
            dtype=np.float64,
            nan="skip",
            n_jobs=_N_JOBS,
        )[0]
        _check_finite_sums(sums, chrom)
        return sums

    chunk_bins = max(1, _WINDOWED_SUM_CHUNK_BP // window)
    result = np.empty(n_bins, dtype=np.float64)
    if n_bins <= chunk_bins:
        width = n_bins * window
        raw = bw.read([chrom], [phase], width=width, missing=0.0, n_jobs=_N_JOBS)
        with parallel_guard():
            _sum_tiles_numba(raw[0], window, result, 0)
        _check_finite_sums(result, chrom)
        return result

    offset = phase
    pos = 0
    remaining = n_bins
    while remaining > 0:
        this_bins = min(remaining, chunk_bins)
        this_width = this_bins * window
        raw = bw.read([chrom], [offset], width=this_width, missing=0.0, n_jobs=_N_JOBS)
        with parallel_guard():
            _sum_tiles_numba(raw[0], window, result, pos)
        pos += this_bins
        offset += this_width
        remaining -= this_bins
    _check_finite_sums(result, chrom)
    return result


def windowed_sum_pair(
    bw_plus, bw_minus, chrom, phase, window, chrom_size, *, has_minus=True, pool=None
):
    """Compute `(fine_plus, fine_minus)` tile sums for one chromosome.

    When both strands live in the same `FigWigReader`, issues a single
    two-track binned `FigWigReader.read(..., bins=window, dtype=np.float64,
    nan='skip')` call so shared compressed chunks are decoded once and no
    per-base buffer is materialized. Otherwise overlaps the two independent
    `windowed_sum` calls on `pool` (exact existing bigWig behavior)."""
    bw_plus = _as_single_track_reader(bw_plus)
    bw_minus = _as_single_track_reader(bw_minus) if has_minus else None

    if not has_minus:
        return windowed_sum(bw_plus, chrom, phase, window, chrom_size), None

    shared = _shared_figwig_reader(bw_plus, bw_minus)
    if shared is not None:
        n_bins = (chrom_size - phase) // window
        if n_bins <= 0:
            return np.zeros(0), np.zeros(0)
        reader, plus_id, minus_id = shared
        width = n_bins * window
        binned = reader.read(
            [chrom],
            [phase],
            width,
            tracks=[plus_id, minus_id],
            bins=window,
            dtype=np.float64,
            nan="skip",
            n_jobs=_N_JOBS,
        )
        fine_plus = np.ascontiguousarray(binned[0, 0])
        fine_minus = np.ascontiguousarray(binned[0, 1])
        _check_finite_sums(fine_plus, chrom)
        _check_finite_sums(fine_minus, chrom)
        return fine_plus, fine_minus

    if pool is not None:
        minus_future = pool.submit(
            windowed_sum, bw_minus, chrom, phase, window, chrom_size
        )
        fine_plus = windowed_sum(bw_plus, chrom, phase, window, chrom_size)
        fine_minus = minus_future.result()
        return fine_plus, fine_minus

    with ThreadPoolExecutor(max_workers=1) as local_pool:
        minus_future = local_pool.submit(
            windowed_sum, bw_minus, chrom, phase, window, chrom_size
        )
        fine_plus = windowed_sum(bw_plus, chrom, phase, window, chrom_size)
        fine_minus = minus_future.result()
        return fine_plus, fine_minus


def _check_finite_sums(sums, chrom):
    """Raises ValueError if windowed_sum's tile sums hold a non-finite value.
    Its reads never extend past the chromosome and `missing=0.0` zeroes
    uncovered bases and stored NaNs, so the only way a sum can be
    non-finite is an infinite value in the bigWig/figwig itself. Checking the
    sums (one per `window` bp) rather than the raw per-bp read keeps this
    cheap."""
    if not np.isfinite(sums).all():
        raise ValueError(
            f"signal track holds an infinite value on {chrom}; dREG input must be "
            f"finite read counts."
        )


def fetch_raw(bw, chrom, start, end, dtype=np.float64):
    """Raw per-bp signal over [start, end), zero-filled at uncovered
    positions AND at any portion of the range outside the chromosome
    (start < 0 or end > chrom size). If the file lacks `chrom` entirely,
    that strand contributes all-zero signal over the requested span. Always
    returns an array of length end - start, of `dtype`. figwig reads
    float32, so dtype=np.float32 skips a full-size cast copy -- what
    features._extract_features_cluster asks for, since its _abs_cumsum
    widens each value to float64 itself.

    The read itself is clamped to the chromosome and the overhang
    zero-padded here, rather than reading past the end and NaN-cleaning:
    figwig returns NaN only past a chromosome's end (`missing=0.0` already
    zeroes uncovered bases and stored NaNs on bigWigs; `FigWigTrackReader`
    zeroes NaNs on float tracks), so the clamp makes the output NaN-free
    without an extra pass on bigWigs or integer figwig tracks.
    Infinite values are passed through; callers check for them (see
    features._check_finite)."""
    bw = _as_single_track_reader(bw)
    length = end - start
    if length <= 0:
        return np.zeros(0, dtype=dtype)
    if chrom not in bw.chrom_sizes:
        return np.zeros(length, dtype=dtype)
    read_start = max(0, start)
    read_end = min(end, bw.chrom_sizes[chrom])
    if read_end <= read_start:
        return np.zeros(length, dtype=dtype)
    if isinstance(bw, FigWigTrackReader):
        raw = bw.read(
            [chrom],
            [read_start],
            width=read_end - read_start,
            missing=0.0,
            n_jobs=_N_JOBS,
            dtype=dtype,
        )
        vals = raw[0]
    else:
        raw = bw.read(
            [chrom],
            [read_start],
            width=read_end - read_start,
            missing=0.0,
            n_jobs=_N_JOBS,
        )
        vals = raw[0].astype(dtype, copy=False)
    if read_start == start and read_end == end:
        return vals
    result = np.zeros(length, dtype=dtype)
    result[read_start - start : read_end - start] = vals
    return result


def fetch_raw_pair(bw_plus, bw_minus, chrom, start, end, dtype=np.float64):
    """Paired `fetch_raw` for `(bw_plus, bw_minus)` over `[start, end)`.

    When both strands share a `FigWigReader`, issues a single two-track
    `FigWigReader.read()` call so shared chunks are decoded once."""
    bw_plus = _as_single_track_reader(bw_plus)
    bw_minus = _as_single_track_reader(bw_minus)
    shared = _shared_figwig_reader(bw_plus, bw_minus)
    if shared is None:
        return (
            fetch_raw(bw_plus, chrom, start, end, dtype=dtype),
            fetch_raw(bw_minus, chrom, start, end, dtype=dtype),
        )

    length = end - start
    if length <= 0:
        return np.zeros(0, dtype=dtype), np.zeros(0, dtype=dtype)
    reader, plus_id, minus_id = shared
    if chrom not in reader.chrom_sizes:
        return np.zeros(length, dtype=dtype), np.zeros(length, dtype=dtype)
    read_start = max(0, start)
    read_end = min(end, reader.chrom_sizes[chrom])
    if read_end <= read_start:
        return np.zeros(length, dtype=dtype), np.zeros(length, dtype=dtype)

    raw = reader.read(
        [chrom],
        [read_start],
        read_end - read_start,
        tracks=[plus_id, minus_id],
        dtype=dtype,
        n_jobs=_N_JOBS,
    )
    vals_p = raw[0, 0]
    vals_m = raw[0, 1]
    if bw_plus.is_float:
        vals_p = _clean_nans(vals_p, missing=0.0)
    if bw_minus.is_float:
        vals_m = _clean_nans(vals_m, missing=0.0)
    if read_start == start and read_end == end:
        return vals_p, vals_m
    res_p = np.zeros(length, dtype=dtype)
    res_m = np.zeros(length, dtype=dtype)
    lo = read_start - start
    hi = read_end - start
    res_p[lo:hi] = vals_p
    res_m[lo:hi] = vals_m
    return res_p, res_m


_CHECK_MIN_CHROM_BP = 100_000
_CHECK_WINDOW_BP = 1_000_000


def check_bigwig(bw, seed=0, *, role=None):
    """Port of dREG's check_bigwig (R/bigwig_check.R), which run_dREG.R
    runs on both strands before doing anything else and stops on failure.
    Samples one window of up to 1 Mb at a random spot on every chromosome
    longer than 100 kb and checks that its values are:

    - integers (a non-integer value means the file was likely normalized),
    - all one sign (a mix means the strands were likely merged),
    - mostly single-base runs: of the runs of consecutive bases equal to 1
      (or -1, if there are no 1s), more than 80% on average must be a
      single base, or the reads were likely mapped as whole regions rather
      than as 3' points. A chromosome only contributes if it has at least
      100 runs, and the check applies only when at least two do.

    When `role='plus'`, also flags negative values on the plus strand (since
    `infp.get_informative_positions` assumes non-negative plus-strand counts,
    so negative plus values indicate swapped plus/minus strands).

    For `FigWigTrackReader`, integer-dtype and whole-genome sign/plus-sign
    checks use the file's precomputed exact `dtype` and `stats` table in O(1),
    and the 3'-point run check still samples chromosomes > 100 kb.

    Returns the list of failed checks as messages (empty if the file
    passes). Like R, it never raises; the caller decides.

    R draws the window's start unseeded (runif). Here it's seeded, so the
    same file always gets the same verdict. The run-counting reproduces one
    quirk of R's loop: it records a spurious single-base entry for the
    first index and never records the final run, so the counted runs are
    one fake point plus every real run but the last."""
    bw = _as_single_track_reader(bw)
    rng = np.random.default_rng(seed)

    is_fw = isinstance(bw, FigWigTrackReader)
    is_integer = True
    is_one_signed = True
    has_negative_plus = False

    if is_fw:
        nonzero = int(bw.stats["nonzero"])
        if nonzero > 0:
            s_min = float(bw.stats["min"])
            s_max = float(bw.stats["max"])
            is_one_signed = (s_min >= 0.0) or (s_max <= 0.0)
            if role == "plus" and s_min < 0.0:
                has_negative_plus = True

    point_fractions = []
    for chrom, size in bw.chrom_sizes.items():
        if size <= _CHECK_MIN_CHROM_BP:
            continue
        start = int(rng.integers(0, size - _CHECK_MIN_CHROM_BP))
        width = min(_CHECK_WINDOW_BP, size - start)
        vals = bw.read([chrom], [start], width=width, missing=0.0, n_jobs=_N_JOBS)[0]

        if not (is_fw and not bw.is_float):
            is_integer &= bool(np.all(np.round(vals) == vals))
        if not is_fw:
            is_one_signed &= bool(np.all(vals >= 0) or np.all(vals <= 0))
            if role == "plus" and bool(np.any(vals < 0)):
                has_negative_plus = True

        idx = np.flatnonzero(vals == 1)
        if idx.size == 0:
            idx = np.flatnonzero(vals == -1)
        if idx.size == 0:
            continue
        breaks = np.flatnonzero(np.diff(idx) != 1)
        run_starts = idx[np.concatenate([[0], breaks + 1])]
        run_ends = idx[np.concatenate([breaks, [idx.size - 1]])]
        lengths = np.concatenate([[0], (run_ends - run_starts)[:-1]])
        if lengths.size >= 100:
            point_fractions.append(np.mean(lengths == 0))

    failures = []
    if not is_integer:
        failures.append("holds non-integer values; it might be normalized")
    if not is_one_signed:
        failures.append("mixes positive and negative values")
    if has_negative_plus and is_one_signed:
        failures.append(
            "holds negative values on the plus strand (plus and minus tracks "
            "may be swapped)"
        )
    if len(point_fractions) > 1 and np.mean(point_fractions) <= 0.8:
        failures.append(
            "looks like reads were mapped to regions, not single 3' positions"
        )
    return failures


def check_signal_pair(pair, seed=0):
    """Run `check_bigwig` on both strands of a `StrandPair`, raising
    `ValueError` listing every failed check."""
    problems = []
    for label, reader, role in (
        (pair.plus_label, pair.plus, "plus"),
        (pair.minus_label, pair.minus, "minus"),
    ):
        for failure in check_bigwig(reader, seed=seed, role=role):
            problems.append(f"{label} {failure}")
    if problems:
        raise ValueError(
            "input tracks don't look like dREG input (unnormalized, "
            "single-signed, 3'-point read counts):\n  "
            + "\n  ".join(problems)
            + "\nSee https://github.com/Danko-Lab/dREG#data-preparation. "
            "Pass --skip-input-check (check_input=False) to run anyway."
        )


def restrict_to_chrom_bounds(df, sizes, clip=False, label="intervals"):
    """Returns `df` (first three columns chrom, start, end) restricted to
    `[0, sizes[chrom]]`, logging a warning with the count of rows changed.

    clip=False drops every row that isn't fully inside its chromosome --
    for single-position tracks (informative/gap-filled positions), where
    a clipped point would no longer sit on its grid and could collide
    with another point at the edge. clip=True instead truncates intervals
    to the chromosome and drops only those left empty -- for peaks, where
    a real peak touching the edge should survive. Rows on chromosomes
    absent from `sizes` are dropped either way.

    Exists because peaks.find_gap_infp reproduces R's score-scaled gap
    filling, which can place points up to ~800bp past a chromosome's end
    or below 0 (GitHub issue #40; dREG's own R has the same behavior and
    its bedGraphToBigWig call fails silently). Those positions are kept
    in pydreg's in-memory results for parity with R; only the written
    files are restricted, since BED/bigWig intervals outside a chromosome
    are invalid (figwig rejects them outright). Returns `df` itself,
    unchanged and uncopied, when every row is already in bounds."""
    if df is None or len(df) == 0:
        return df
    chrom_col, start_col, end_col = df.columns[0], df.columns[1], df.columns[2]
    size = df[chrom_col].map(sizes)
    known = size.notna().to_numpy()
    size = size.fillna(0).to_numpy()
    starts = df[start_col].to_numpy()
    ends = df[end_col].to_numpy()

    if not clip:
        keep = known & (starts >= 0) & (ends <= size)
        n_bad = int((~keep).sum())
        if n_bad == 0:
            return df
        logger.warning(
            "dropping %d of %d %s outside their chromosome's bounds",
            n_bad, len(df), label,
        )
        return df[keep]

    new_starts = np.maximum(starts, 0).astype(starts.dtype, copy=False)
    new_ends = np.minimum(ends, size).astype(ends.dtype, copy=False)
    keep = known & (new_ends > new_starts)
    changed = keep & ((new_starts != starts) | (new_ends != ends))
    n_dropped = int((~keep).sum())
    n_clipped = int(changed.sum())
    if n_dropped == 0 and n_clipped == 0:
        return df
    logger.warning(
        "clipping %d and dropping %d of %d %s extending outside their "
        "chromosome's bounds",
        n_clipped, n_dropped, len(df), label,
    )
    df = df.copy()
    df[start_col] = new_starts
    df[end_col] = new_ends
    return df[keep]


def write_bed_gz(df, path, columns=None):
    """Sorts `df` by (chrom, start) and writes it as a bgzipped, tabix-indexed
    BED file at `path` (which should end in .bed.gz), along with `path + '.tbi'`.
    `columns` selects and orders the columns to write (defaults to all of df's
    columns); the first three must be chrom, start, end. Returns the .bed.gz
    path."""
    if columns is not None:
        df = df[columns]
    chrom_col, start_col, end_col = df.columns[0], df.columns[1], df.columns[2]
    df = df.copy()
    # Genomic coordinates must be integers; upstream arithmetic (e.g. in
    # pydreg.rfsplit) can leave them as whole-numbered floats, which looks
    # sloppy in text output and breaks write_bigwig's strict int contract
    # below -- enforce int here, once, for every writer.
    df[start_col] = df[start_col].astype(int)
    df[end_col] = df[end_col].astype(int)
    if not _is_sorted_bed(df, chrom_col, start_col):
        df = df.sort_values([chrom_col, start_col], kind="stable")

    assert path.endswith(".bed.gz")
    return write_bgzf_bed_and_tabix(df, path)


def _is_sorted_bed(df, chrom_col, start_col):
    n = len(df)
    if n <= 1:
        return True
    chroms = df[chrom_col].to_numpy()
    starts = df[start_col].to_numpy()
    same_chrom = chroms[1:] == chroms[:-1]
    if not np.all(starts[1:][same_chrom] >= starts[:-1][same_chrom]):
        return False
    diff_idx = np.flatnonzero(~same_chrom)
    if diff_idx.size == 0:
        return True
    try:
        return bool(np.all(chroms[diff_idx] < chroms[diff_idx + 1]))
    except TypeError:
        return False


def write_bigwig(path, sizes, df, value_col=None, n_jobs=None):
    """Writes `df` (columns chrom, start, end, [value]) as a bigWig track at
    `path`. `value_col` names the value column if df has more than 3 columns
    (defaults to the 4th column). Input is sorted by (chrom, start) first if
    not already sorted -- bigWig requires non-overlapping, sorted intervals."""
    chrom_col, start_col, end_col = df.columns[0], df.columns[1], df.columns[2]
    if value_col is None:
        value_col = df.columns[3]
    if not _is_sorted_bed(df, chrom_col, start_col):
        df = df.sort_values([chrom_col, start_col], kind="stable")

    writer_jobs = _N_JOBS if n_jobs is None else n_jobs
    with BigWigWriter(path, sizes, n_jobs=writer_jobs) as bw:
        bw.write(
            df[chrom_col].to_numpy(),
            df[start_col].to_numpy().astype(int, copy=False),
            df[value_col].to_numpy().astype(float, copy=False),
            ends=df[end_col].to_numpy().astype(int, copy=False),
        )


def write_figwig_tracks(
    path,
    sizes,
    group_specs,
    *,
    attributes=None,
    genome=None,
    append=False,
    n_jobs=None,
):
    """Write one or more track groups into a figwig (`.fw`) file at `path`
    (creating it or appending atomically when `append=True`).

    `group_specs` is a sequence of `(track_metas, df, value_cols)` tuples where:
      - `track_metas`: a track metadata dict (for a 1-track group) or a list of
        dicts (for a multi-track group sharing identical interval coordinates).
      - `df`: DataFrame whose first three columns are `(chrom, start, end)`, or
        `None`/empty to leave those tracks all-zero.
      - `value_cols`: column name (for a 1-track group) or list of column names
        (matching `track_metas`).

    Unwritten bases are 0.0 (preserving compact sparse/run compression on
    `infp` and attribution tracks). Returns `path`.
    """
    tracks = []
    groups = []
    normalized = []
    for metas, df, value_cols in group_specs:
        if isinstance(metas, dict):
            meta_list = [dict(metas)]
            col_list = [value_cols] if isinstance(value_cols, str) else list(value_cols)
        else:
            meta_list = [dict(m) for m in metas]
            col_list = [value_cols] if isinstance(value_cols, str) else list(value_cols)
        if len(meta_list) != len(col_list):
            raise ValueError(
                f"track metadata count ({len(meta_list)}) != value_cols count "
                f"({len(col_list)})"
            )
        names = []
        for m in meta_list:
            m.setdefault("dtype", "float32")
            tracks.append(m)
            names.append(m["name"])
        groups.append(names)
        normalized.append((names, df, col_list))

    writer_jobs = _N_JOBS if n_jobs is None else n_jobs
    writer_sizes = None if append else sizes
    with FigWigWriter(
        path,
        writer_sizes,
        tracks,
        genome=None if append else genome,
        attributes=attributes,
        groups=groups,
        n_jobs=writer_jobs,
        append=append,
    ) as fw:
        for names, df, col_list in normalized:
            if df is None or len(df) == 0:
                continue
            chrom_col, start_col, end_col = df.columns[0], df.columns[1], df.columns[2]
            if not _is_sorted_bed(df, chrom_col, start_col):
                df = df.sort_values([chrom_col, start_col], kind="stable")
            chroms = df[chrom_col].to_numpy()
            starts = df[start_col].to_numpy().astype(np.int64, copy=False)
            ends = df[end_col].to_numpy().astype(np.int64, copy=False)
            if len(names) == 1:
                vals = df[col_list[0]].to_numpy().astype(np.float32, copy=False)
                fw.write(chroms, starts, vals, ends=ends, tracks=names[0])
            else:
                vals = np.column_stack(
                    [df[c].to_numpy().astype(np.float32, copy=False) for c in col_list]
                )
                fw.write(chroms, starts, vals, ends=ends, tracks=names)
    return path
