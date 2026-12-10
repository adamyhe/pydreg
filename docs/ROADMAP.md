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

## 1. Peak-calling p-value (`stats.pmv_laplace`) — highest remaining wall-time lever

On fast GPUs (L40S / A100), `peaks.call_peaks` accounts for 31–50% of total
wall time, and `stats.pmv_laplace` is ~97.5% of block CPU time.

### 1a. Exact short-circuit for provably-`1.0` small-$z$ boxes + hoisted Cholesky
- **Opportunity**: By the Bonferroni union bound, for $X \sim \mathcal{N}(0, \Sigma)$
  and symmetric box $[-s, s]$, $1 - P(-s < X < s) \le 2\sum_i \Phi(-s_i/\sqrt{\Sigma_{ii}})$.
  Whenever $\min_i (|x_i|/\sqrt{\Sigma_{ii}})/\sqrt{z_i} > 9.0$, $1 - 10\Phi(-9.0) = 1.0$
  exactly in IEEE 754 float64 (`max|1 - pi| = 0.0` empirically). Across realistic
  dREG covariance matrices and peak scores, 19–35+ of the ~99 evaluated z-grid
  points (`z <= 0.02..0.5`) satisfy this and currently execute full Cholesky +
  QMC integration only to return `1.0`. Similarly, `p_norm` can short-circuit
  when $\min_i (|x_i|/\sqrt{\Sigma_{ii}}) > 9.0$, and `z[45] == 1.0` can reuse
  `p_norm`. Separately, `_permuted_cholesky_numba` can be hoisted out of
  `_qmvn_adaptive`'s adaptive growth `while` loop so multi-round boxes don't
  recompute the same factorization.
- **Validation needed**: Update `test_pmv_laplace_tail_tol_zero_matches_long_standing_eval_count`
  (which currently pins `n_evals == 272` before small-$z$ skipping) and confirm
  end-to-end peak calling parity on Jurkat ChRO-seq / G1.

### 1b. Weight-aware per-term `abseps` in `pmv_laplace`
- **Opportunity**: `pmv_laplace` sums `c_i * pi` where `c_i = widths[i] * exp(-z[i])`
  spans 5 orders of magnitude (`0.0736` at `z=1.0` down to `4.2e-7` at `z=14.0`).
  `_qmvn_adaptive` currently enforces a flat `abseps = 1e-3` on `pi` even at
  `z = 5..10`, spending 4–5 QMC growth rounds (~500–800 µs each) to reduce
  `p_max` error by `~2e-8`. Because randomized QMC is unbiased, setting
  `abseps_i = max(eps, min(0.1, eps_contrib / c_i))` avoids oversolving
  negligible-weight terms without introducing the directional bias seen with
  z-grid thinning.
- **Preliminary measurement** (hard 5D Toeplitz box, 30 reps):
  - `eps_contrib = 1e-5`: **1.37× faster**, mean diff `8.5e-6`, std `6.2e-5` (vs `5.9e-5` baseline).
  - `eps_contrib = 2e-5`: **1.44× faster**, std `6.7e-5`.
  - `eps_contrib = 5e-5`: **2.45× faster**, std `1.07e-4`.
- **Validation needed**: Full-genome real-data benchmark across the 12 dREG
  reference libraries confirming peak Jaccard index vs real dREG stays within
  the existing seed-to-seed noise band (~0.9997).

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
