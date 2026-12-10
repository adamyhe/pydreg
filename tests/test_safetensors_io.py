import json
import struct

import numpy as np
import pytest
from safetensors.numpy import save_file

from pydreg._safetensors_io import _LoadedSafetensors, open_safetensors

try:
    from compression import zstd as _stdlib_zstd
except ImportError:
    _stdlib_zstd = None


def _compress_zst(raw):
    if _stdlib_zstd is not None:
        return _stdlib_zstd.compress(raw)
    import zstandard

    return zstandard.ZstdCompressor().compress(raw)


def _compress_zst_streaming(src_path, dst_path):
    if _stdlib_zstd is not None:
        with open(src_path, "rb") as src, _stdlib_zstd.open(dst_path, "wb") as dst:
            dst.write(src.read())
        return
    import zstandard

    cctx = zstandard.ZstdCompressor()
    with open(src_path, "rb") as src, open(dst_path, "wb") as dst:
        with cctx.stream_writer(dst) as writer:
            writer.write(src.read())


def _write_synthetic(path, compress):
    tensors = {
        "weights": np.arange(12, dtype=np.float64).reshape(3, 4),
        "bias": np.array([1.5, -2.5], dtype=np.float64),
    }
    metadata = {"gamma": "0.5", "shape_list": "[1, 2, 3]"}
    save_file(tensors, path, metadata=metadata)

    if compress:
        with open(path, "rb") as f:
            raw = f.read()
        compressed_path = path + ".zst"
        with open(compressed_path, "wb") as f:
            f.write(_compress_zst(raw))
        return compressed_path, tensors, metadata
    return path, tensors, metadata


def test_open_safetensors_reads_plain_file(tmp_path):
    path, tensors, metadata = _write_synthetic(str(tmp_path / "model.safetensors"), compress=False)

    with open_safetensors(path) as f:
        assert f.metadata() == metadata
        np.testing.assert_array_equal(f.get_tensor("weights"), tensors["weights"])
        np.testing.assert_array_equal(f.get_tensor("bias"), tensors["bias"])


def test_open_safetensors_decompresses_zst_file(tmp_path):
    path, tensors, metadata = _write_synthetic(str(tmp_path / "model.safetensors"), compress=True)
    assert path.endswith(".zst")

    with open_safetensors(path) as f:
        assert f.metadata() == metadata
        np.testing.assert_array_equal(f.get_tensor("weights"), tensors["weights"])
        np.testing.assert_array_equal(f.get_tensor("bias"), tensors["bias"])


def test_open_safetensors_zst_matches_plain():
    """The .zst and plain paths must agree on both metadata and tensors --
    catches a bug where one path's header/tensor parsing silently diverges
    from the other's."""
    import tempfile
    import os

    tmpdir = tempfile.mkdtemp()
    try:
        plain_path, tensors, metadata = _write_synthetic(
            os.path.join(tmpdir, "model.safetensors"), compress=False
        )
        zst_path, _, _ = _write_synthetic(
            os.path.join(tmpdir, "model2.safetensors"), compress=True
        )

        with open_safetensors(plain_path) as f_plain, open_safetensors(zst_path) as f_zst:
            assert f_plain.metadata() == f_zst.metadata()
            for name in tensors:
                np.testing.assert_array_equal(
                    f_plain.get_tensor(name), f_zst.get_tensor(name)
                )
    finally:
        import shutil

        shutil.rmtree(tmpdir)


def test_open_safetensors_returns_zero_copy_writable_views(tmp_path):
    path = str(tmp_path / "model.safetensors")
    tensors = {
        "f64": np.arange(12, dtype=np.float64).reshape(3, 4),
        "i32": np.array([[1, -2, 3], [4, 5, -6]], dtype=np.int32),
        "f32": np.array([0.25, -0.5], dtype=np.float32),
    }
    save_file(tensors, path, metadata={"k": "v"})

    with open_safetensors(path) as f:
        for name, expected in tensors.items():
            got = f.get_tensor(name)
            np.testing.assert_array_equal(got, expected)
            assert got.dtype == expected.dtype
            assert got.flags.writeable
            assert got.base is not None


def test_open_safetensors_zst_handles_streaming_frame_without_content_size(tmp_path):
    plain = str(tmp_path / "model.safetensors")
    expected = {"w": np.arange(20, dtype=np.float64).reshape(4, 5)}
    save_file(expected, plain, metadata={"a": "1"})

    # Streaming compression omits the content size from the zstd frame header
    # (on python-zstandard), exercising the unknown-size fallback path in
    # _decompress_zst_into_bytearray.
    zst_path = plain + ".zst"
    _compress_zst_streaming(plain, zst_path)

    with open_safetensors(zst_path) as f:
        assert f.metadata() == {"a": "1"}
        np.testing.assert_array_equal(f.get_tensor("w"), expected["w"])


def _pack_raw_safetensors(header_obj, payload=b""):
    header_bytes = json.dumps(header_obj).encode("utf-8")
    return bytearray(struct.pack("<Q", len(header_bytes)) + header_bytes + payload)


@pytest.mark.parametrize(
    "bad_buf, match",
    [
        (bytearray(b"short"), "shorter than 8-byte"),
        (bytearray(struct.pack("<Q", 200_000_000)), "exceeds"),
        (bytearray(struct.pack("<Q", 100) + b"{}"), "exceeds file size"),
        (
            _pack_raw_safetensors({"x": {"dtype": "BAD", "shape": [1], "data_offsets": [0, 8]}}, b"\x00" * 8),
            "Unsupported safetensors dtype",
        ),
        (
            _pack_raw_safetensors({"x": {"dtype": "F64", "shape": [-1], "data_offsets": [0, 8]}}, b"\x00" * 8),
            "Invalid safetensors shape",
        ),
        (
            _pack_raw_safetensors({"x": {"dtype": "F64", "shape": [2], "data_offsets": [0, 16]}}, b"\x00" * 8),
            "Out-of-bounds",
        ),
        (
            _pack_raw_safetensors({"x": {"dtype": "F64", "shape": [2], "data_offsets": [0, 8]}}, b"\x00" * 8),
            "byte length mismatch",
        ),
    ],
)
def test_loaded_safetensors_rejects_malformed_inputs(bad_buf, match):
    with pytest.raises(ValueError, match=match):
        _LoadedSafetensors(bad_buf)
