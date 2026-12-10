"""Opens a .safetensors file, transparently decompressing a .safetensors.zst
first if that's what was given. Measured compression on these models is
substantial (RF: ~88% smaller; SVR: ~76% smaller at zstd level 19) and
safetensors itself has no built-in compression, so distributing the .zst
form (e.g. on HF) and decompressing on load is worth the one extra step.

Loads directly into a single writable `bytearray` and parses the safetensors
header directly, returning zero-copy NumPy views via `np.frombuffer` rather
than calling `safetensors.numpy.load(bytes)` or `safe_open(tmp_path)`:

- `safe_open().get_tensor()` was previously measured at ~3.65s for the
  605,187 x 360 float64 SVR (~1.74 GB decompressed) vs ~0.52s for
  `safetensors.numpy.load(bytes)`.
- `safetensors.numpy.load(bytes)` still copies all 1.74 GB out of the
  decompressed bytes into fresh NumPy arrays while the raw buffer is still
  alive (~3.5 GB peak RAM during load). Streaming `.zst` decompression
  straight into one `bytearray` and slicing zero-copy views drops peak load
  RAM to ~1.74 GB, saves the ~0.52s memcpy, and removes `safetensors` as a
  runtime dependency altogether while keeping the exact same format-level
  safety guarantees (pure JSON + raw bytes, strict bounds/dtype/shape
  validation, zero code execution).

On Python 3.14+, decompression uses the standard library's `compression.zstd`
(PEP 784); on Python 3.11-3.13, it falls back to `zstandard`.
"""

import contextlib
import json
import math
import os
import struct

import numpy as np

# Matches the safetensors specification's 100 MB header size limit.
_MAX_HEADER_SIZE = 100_000_000

# Explicit little-endian dtype map for the safetensors format.
_SAFETENSORS_DTYPES = {
    "BOOL": np.dtype("?"),
    "U8": np.dtype("<u1"),
    "I8": np.dtype("<i1"),
    "U16": np.dtype("<u2"),
    "I16": np.dtype("<i2"),
    "U32": np.dtype("<u4"),
    "I32": np.dtype("<i4"),
    "U64": np.dtype("<u8"),
    "I64": np.dtype("<i8"),
    "F16": np.dtype("<f2"),
    "F32": np.dtype("<f4"),
    "F64": np.dtype("<f8"),
}


def _read_plain_into_bytearray(path):
    size = os.path.getsize(path)
    buf = bytearray(size)
    view = memoryview(buf)
    pos = 0
    with open(path, "rb") as f:
        while pos < size:
            n = f.readinto(view[pos:])
            if not n:
                break
            pos += n
    if pos != size:
        del buf[pos:]
    return buf


def _decompress_zst_into_bytearray(path):
    try:
        from compression import zstd as stdlib_zstd
    except ImportError:
        stdlib_zstd = None

    if stdlib_zstd is not None:
        buf = bytearray()
        with stdlib_zstd.open(path, "rb") as reader:
            while True:
                chunk = reader.read(8 * 1024 * 1024)
                if not chunk:
                    break
                buf.extend(chunk)
        return buf

    import zstandard

    with open(path, "rb") as f:
        head = f.read(18)
        f.seek(0)
        content_size = -1
        if head:
            try:
                content_size = zstandard.get_frame_parameters(head).content_size
            except Exception:
                content_size = -1

        decomp = zstandard.ZstdDecompressor()
        known_size = (
            content_size >= 0
            and content_size != zstandard.CONTENTSIZE_UNKNOWN
            and content_size != zstandard.CONTENTSIZE_ERROR
        )
        if known_size:
            buf = bytearray(content_size)
            view = memoryview(buf)
            pos = 0
            with decomp.stream_reader(f) as reader:
                while pos < content_size:
                    n = reader.readinto(view[pos:])
                    if not n:
                        break
                    pos += n
                extra = reader.read(1)
                if extra:
                    buf.extend(extra)
                    buf.extend(reader.read())
                elif pos != content_size:
                    del buf[pos:]
            return buf

        buf = bytearray()
        with decomp.stream_reader(f) as reader:
            while True:
                chunk = reader.read(8 * 1024 * 1024)
                if not chunk:
                    break
                buf.extend(chunk)
        return buf


class _LoadedSafetensors:
    """Duck-types the two `safe_open(...)` methods pydreg.models actually
    uses (`metadata()`, `get_tensor(name)`), backed by zero-copy writable
    NumPy views into a single in-memory `bytearray`."""

    def __init__(self, buf):
        if len(buf) < 8:
            raise ValueError("Invalid safetensors file: shorter than 8-byte header length")
        header_len = struct.unpack("<Q", buf[:8])[0]
        if header_len > _MAX_HEADER_SIZE:
            raise ValueError(
                f"Invalid safetensors file: header length {header_len} exceeds "
                f"{_MAX_HEADER_SIZE} byte limit"
            )
        data_offset = 8 + header_len
        if data_offset > len(buf):
            raise ValueError(
                f"Invalid safetensors file: header length {header_len} exceeds "
                f"file size {len(buf)}"
            )
        header = json.loads(bytes(buf[8:data_offset]).decode("utf-8"))
        if not isinstance(header, dict):
            raise ValueError("Invalid safetensors file: header must be a JSON object")

        metadata = header.get("__metadata__", {})
        if not isinstance(metadata, dict):
            raise ValueError("Invalid safetensors file: __metadata__ must be a JSON object")
        self._metadata = metadata

        data_len = len(buf) - data_offset
        tensors = {}
        for name, info in header.items():
            if name == "__metadata__":
                continue
            if not isinstance(info, dict):
                raise ValueError(f"Invalid safetensors tensor entry for {name!r}")
            dtype_str = info.get("dtype")
            if dtype_str not in _SAFETENSORS_DTYPES:
                raise ValueError(
                    f"Unsupported safetensors dtype {dtype_str!r} for tensor {name!r}"
                )
            dtype = _SAFETENSORS_DTYPES[dtype_str]

            shape = info.get("shape")
            if not isinstance(shape, list) or not all(
                isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in shape
            ):
                raise ValueError(f"Invalid safetensors shape {shape!r} for tensor {name!r}")

            offsets = info.get("data_offsets")
            if (
                not isinstance(offsets, list)
                or len(offsets) != 2
                or not all(isinstance(o, int) and not isinstance(o, bool) for o in offsets)
            ):
                raise ValueError(
                    f"Invalid safetensors data_offsets {offsets!r} for tensor {name!r}"
                )
            start, end = offsets
            if start < 0 or end < start or end > data_len:
                raise ValueError(
                    f"Out-of-bounds safetensors offsets [{start}, {end}] for tensor "
                    f"{name!r} (data section is {data_len} bytes)"
                )

            n_elems = math.prod(shape) if shape else 1
            expected_bytes = n_elems * dtype.itemsize
            if end - start != expected_bytes:
                raise ValueError(
                    f"Safetensors byte length mismatch for tensor {name!r}: "
                    f"offsets span {end - start} bytes, shape {shape} * {dtype.itemsize} "
                    f"requires {expected_bytes}"
                )

            arr = np.frombuffer(
                buf, dtype=dtype, count=n_elems, offset=data_offset + start
            ).reshape(shape)
            tensors[name] = arr

        self._tensors = tensors

    def metadata(self):
        return self._metadata

    def get_tensor(self, name):
        return self._tensors[name]


@contextlib.contextmanager
def open_safetensors(path):
    if path.endswith(".zst"):
        buf = _decompress_zst_into_bytearray(path)
    else:
        buf = _read_plain_into_bytearray(path)

    yield _LoadedSafetensors(buf)
