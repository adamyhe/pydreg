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

## 2. Slim the `[gpu]` optional dependency (~1.45 GB reduction)

- **Opportunity**: `cupy-cuda12x[ctk]` resolves to
  `cuda-toolkit[cublas,cudart,cufft,curand,cusolver,cusparse,nvrtc]==12.*`
  (~2.62 GB of NVIDIA libraries). `pydreg` only uses `cublas`, `cudart`, and
  `nvrtc`; the other four libraries (`cufft` 294 MB, `curand` 169 MB,
  `cusolver` 495 MB, `cusparse` 487 MB) add **~1.45 GB** of unused wheel
  footprint.
- **Plan**: Replace `cupy-cuda12x[ctk]>=13.0` with
  `cupy-cuda12x>=14.0` + `cuda-toolkit[cublas,cudart,nvrtc]==12.*` (plus
  `nvjitlink` if required by NVRTC/cuBLAS on clean nodes).
- **Validation needed**: Clean-venv test on a Linux NVIDIA node with only the
  GPU driver installed (no system CUDA toolkit / `nvcc` / `CUDA_HOME`) to
  confirm CuPy import, cuBLAS `sgemm`, and `RawKernel` NVRTC compilation all
  succeed without the excluded libraries.

---

## 3. Further System RAM & DataFrame Optimizations

### 3a. Compact dtypes for `dense_infp` / `infp_bed`
- **Opportunity**: On deep libraries like G1 (22.3M rows in `dense_infp`),
  `chrom` (object strings, ~178+ MB) and `infp` (int64 0/1 flag, ~178 MB) add
  ~350+ MB per copy. Using an ordered `pd.Categorical` (lexicographically sorted
  categories) for `chrom` and `int8` for `infp` reduces both to ~22 MB each and
  speeds up `groupby`/`sort_values`.
- **Validation needed**: Confirm downstream `figwig.BigWigWriter`, `to_csv`,
  and external Python API callers handle `Categorical` `chrom` cleanly without
  unexpected dtype conversions or `observed=False` groupby pitfalls.

### 3b. Release `model.SV` on GPU backends immediately after the first-batch smoke test
- **Opportunity**: Currently `pipeline.run()` frees `model` (1.62 GiB float64
  `SV`) after `get_dense_infp()` finishes (before `call_peaks()`). On `cupy`
  and `mlx` runs, `model.SV` is actually never read again after chunk 0's 8-row
  smoke test passes—releasing it right after chunk 0 would save an additional
  1.62 GiB during `get_dense_infp()` as well.
- **Design note**: Keep `DREGModel` untouched when callers construct it directly
  via the Python API; only allow opt-in release inside `pipeline.run()` where
  `model` is private to the run.

### 3c. Single-pass dual-strand `features._binned_sums_batch_numba`
- **Opportunity**: `_extract_features_cluster` currently runs
  `_binned_sums_batch` separately for `csum_fwd` and `csum_rev`, concatenates
  them into a temporary `(m, 360)` buffer, and copies into `out[order[s:e]]`.
  Passing `out`, `order[s:e]`, `csum_fwd`, and `csum_rev` into one numba kernel
  eliminates 3 intermediate allocations, 2 copies, and 1 `prange` barrier per
  cluster.

### 3d. Fused single-pass `infp.py` `WINDOW_AND` scan
- **Opportunity**: After skipping 7/9 redundant `WINDOW_OR` phases, the
  remaining compute in `_scan_chrom` is the 9 `WINDOW_AND` (`ratio = 20`)
  passes. Fusing all 9 sliding-window sums into one parallel numba pass writing
  directly to the compact `mask` eliminates the 18 intermediate `plus_and` /
  `minus_and` arrays.

---

## 4. Secondary / Trade-off Items

- **GPU `pydreg_rbf_gemv` micro-tuning** ([backend.py](file:///home/adamyhe/github/pydreg/src/pydreg/backend.py#L409-L434)) *(deprioritized)*:
  CUDA-event profiling on an RTX 5080 (4,096 queries × 605,187 SVs) measured
  `pydreg_rbf_gemv` at **13.1 ms** (18.7% of fp32 / 25.0% of tf32 scoring),
  already achieving **~756 GB/s (~79% of theoretical peak GDDR7 bandwidth)**.
  Even reaching 100% peak bandwidth would save at most ~2.7 ms (<4–5% of
  scoring time), so `float4`/warp-shuffle tuning is low priority.
- **CPU `DREGModel.predict` SV chunk tuning** ([models.py](file:///home/adamyhe/github/pydreg/src/pydreg/models.py#L197)):
  Benchmark smaller `chunk` defaults (e.g. 2048–4096 vs 20,000) to keep the
  reusable `cross` buffer L3-cache-resident between BLAS GEMM and
  `_rbf_accumulate` on CPU-only runs.
- **Lazy CLI imports** ([cli.py](file:///home/adamyhe/github/pydreg/src/pydreg/cli.py#L8)):
  Importing `pydreg.cli` currently takes ~1.07 s (dominated by `scipy.stats`
  at ~480 ms) before `argparse` runs. Deferring `pipeline`/`stats` imports
  until after `parse_args()` drops `pydreg --help` to ~20 ms (update
  `tests/test_cli.py`'s monkeypatch target alongside).
- **Optional `pysam` removal (~76 MB, htslib C wheel, no Windows wheels)**:
  `pysam` is only used for `pysam.tabix_index` on the 4 small output BED files
  ([io.py](file:///home/adamyhe/github/pydreg/src/pydreg/io.py#L269)). A ~150-line
  pure-Python `zlib` BGZF + `.tbi` writer would drop the heaviest remaining
  non-numeric C dependency and eliminate writing/re-reading uncompressed temp
  `.bed` files, at the cost of owning and testing the tabix binary format.
