# pydreg Optimization Roadmap

Follow-up optimization opportunities identified during the 2026-12-09 package
audit that were intentionally deferred from the 100%-exact PR because they
either require full real-data / GPU-hardware validation (Jaccard parity against
real dREG, or testing on a toolkit-free CUDA machine) or involve a deliberate
API/maintainability trade-off.

Each item keeps the project's ground rule from [`PERF_LOG.md`](PERF_LOG.md):
no optimization ships unless output stays unchanged (or within the existing
QMC noise floor for stochastic peak calling, verified against real dREG
libraries).

---

## 1. Peak-calling p-value (`stats.pmv_laplace`) — *shipped on `pmv-laplace-opt`*

Implemented and validated on `Jurkat_ChROseq_1` (RTX 5080, `--cores 16 --seed 0`):
- Exact Bonferroni union-bound short-circuit (`min(|x|/sd)/sqrt(z) > 9.0` →
  exact `1.0` in float64) + `z == 1.0` reuse of `p_norm` + hoisted
  `_permuted_cholesky_numba` across adaptive growth rounds.
- Unbiased weight-aware per-term `abseps_i = max(eps, min(0.1, eps * 0.02 / c_i))`.
- Measured on `Jurkat_ChROseq_1`: CDF evals **−31.6%** (7.67M → 5.25M),
  `pmv_laplace` CPU **1.46× faster**, `calling peaks` wall time **1.52× faster**
  (96.4 s → 63.6 s vs `v1.0.1`), end-to-end **4.96 min → 4.03 min (1.23×)**,
  peak Jaccard vs real dREG **0.999793** (vs `v1.0.1`'s 0.999816).
- **Remaining validation before merging**: spot-check peak Jaccard across the
  full 12-library dREG benchmark set when convenient.

---

## 2. Slim the `[gpu]` optional dependency (~1.54 GB reduction) — *shipped on `rss-and-slim-gpu`*

Verified via `/proc/self/maps` on an RTX 5080 (fp32 + tf32) that `pydreg`
only loads `cublas` (`libcublas`/`libcublasLt`) and `nvrtc`
(`libnvrtc`/`libnvrtc-builtins`). Replaced `cupy-cuda12x[ctk]` with
`cupy-cuda12x>=13.0` + `cuda-toolkit[cublas,cudart,nvrtc]==12.*`, dropping
~1.54 GB of unused wheels (`cufft`, `curand`, `cusolver`, `cusparse`,
`nvjitlink`).
- **Remaining validation**: confirm clean-venv install on a driver-only Linux
  GPU node with no system CUDA toolkit.

---

## 3. Further System RAM & DataFrame Optimizations

- **Early `model.SV` release & `get_dense_infp` cleanup** — *shipped on `rss-and-slim-gpu`*:
  Dropping the 1.62 GiB host float64 `SV` array after chunk 0's GPU smoke test,
  avoiding `infp_bed.copy()`, and storing the `infp` flag as `np.int8` cut
  `Jurkat_ChROseq_1` peak RSS from **4.88 GiB → 3.96 GiB** (**−2.31 GiB /
  −37%** total vs `v1.0.1`'s 6.27 GiB).
- **Remaining optional item — `Categorical` `chrom` on `dense_infp`**:
  Could save ~54 MB on Jurkat (~156 MB on G1's 22.3M rows), at the cost of
  handling `Categorical` semantics across downstream pandas/external callers.
- **Measured and rejected** (see [`PERF_LOG.md`](PERF_LOG.md) 2026-12-09):
  - Dual-strand `features` binning (1.44× isolated, only 1.15 s total / 0 s GPU wall).
  - Fused `infp` OR+AND kernel (2.52× isolated, only 0.36 s genome-wide).
  - CUDA `float4` + warp-shuffle `pydreg_rbf_gemv` (1.06× on RTX 5080, only 1.19 s total).

---

## 4. Secondary / Trade-off Items

- **Lazy CLI imports** — *shipped on `rss-and-slim-gpu`*: `pydreg --help`
  dropped from ~1,068 ms → 66 ms without importing `scipy`/`numba`/`pandas`.
- **CPU `DREGModel.predict` SV chunk tuning** ([models.py](file:///home/adamyhe/github/pydreg/src/pydreg/models.py#L197)):
  Benchmark smaller `chunk` defaults (e.g. 2048–4096 vs 20,000) to keep the
  reusable `cross` buffer L3-cache-resident between BLAS GEMM and
  `_rbf_accumulate` on CPU-only runs.
- **Pure-Python BGZF + Tabix writer (`pysam` removed from runtime deps)** — *shipped on `drop-pysam`*:
  Replaced `pysam.tabix_index` (~76 MB htslib wheel, no Windows wheels) with
  `src/pydreg/_tabix.py` (`zlib` + `struct` only), streaming directly to
  `.bed.gz` + `.bed.gz.tbi` without uncompressed temp files. `pysam` remains in
  `[dependency-groups] dev` so `tests/test_tabix.py` and `tests/test_io.py`
  continuously cross-validate against real `htslib` (`pysam.TabixFile`).
