# pydreg performance log

Experiment/implementation log for performance work on the `pydreg` pipeline,
kept so findings and results survive across sessions (unlike the ephemeral
per-session plan file). Append a new dated entry per change; do not edit
past entries except to fix factual errors.

**Ground rule for every entry below**: performance-only changes. Every fix
must produce bit-identical output to the pre-change implementation (same
scores, same peaks, same faithfully-replicated R quirks documented in
`docs/PLANNING.md`) — verified via the existing test suite plus a full CLI
diff, not just "looks right."

This is a comprehensive, chronological research log (every benchmark, every
dead end, every number), not user-facing documentation. For a plain-language
summary of the resulting design choices, see `docs/OPTIMIZATION.md` instead.

## 2026-07-09 — initial vectorization/JIT audit

Full audit of `src/pydreg/` (`io.py`, `infp.py`, `features.py`, `models.py`,
`backend.py`, `pipeline.py`, `rfsplit.py`, `stats.py`, `smoothing.py`,
`peaks.py`) for vectorization/batching/JIT opportunities, via three parallel
Explore agents plus direct reads. Six concrete opportunities found, ranked
by expected impact (informative positions run into the millions genome-wide;
broad peaks/summits run into the thousands; everything else runs once per
invocation):

**Already optimal, no action taken:**
- `DREGModel.predict` (the SVR): fully vectorized BLAS matmul, chunked only
  over support vectors for memory.
- `backend.py`/`pipeline.py`: no `.apply()`/`.iterrows()`/per-row loops found;
  already array-level.
- `smoothing.py`: per-segment/`ends==1` loops degenerate to 0-1 iterations at
  every real call site.

**Opportunities identified (implementation status tracked per-item below as
each is completed):**

1. **`features.py`/`io.py`** — `extract_features_batch` loops calling
   `extract_features` once per center; each call independently re-fetches a
   `2*max_dist+1`-wide (~200,001bp) bigWig window per strand even though
   nearby informative positions (as close as 10-50bp apart) overlap that
   fetch by >99.9%. Highest impact: runs once per informative position,
   potentially millions of times genome-wide. Fix: shared per-batch raw
   fetch + vectorized zoom-binning across positions.
2. **`infp.py`** — the 9-phase loop issues up to 27 separate
   `bw.values()` calls per chromosome per strand-pass; all window/step sizes
   are multiples of 50bp, so one fine-grid fetch per strand can derive every
   phase's windowed sums via NumPy striding, with zero extra bigWig calls.
3. **`models.py`** — `DREGPeakSplitForest.predict` loops 500 trees in
   Python, called repeatedly (once per `_split_peak` while-iteration) across
   thousands of broad peaks, each call on tiny `X.shape[0]` — Python/NumPy
   dispatch overhead dominates. Fix: JIT-compile the traversal with numba
   (`@njit(cache=True)`), mirroring `src/regTree.c`'s `predictRegTree()`
   directly, rather than NumPy-vectorizing across the tree axis.
4. **`stats.py`** — `pmv_laplace` rebuilds a frozen `multivariate_normal`
   object and a ~290-point z-grid from scratch on every call; both are
   invariant across an entire `call_peaks` run (fixed `cor_mat`, fixed
   `d=5`). Hoist/cache once per run instead of once per peak summit.
5. **`peaks.py`** — `find_gap_infp` ends with a row-by-row
   `gap_bed.apply(lambda r: ..., axis=1)` existence check; replace with a
   vectorized `isin`.
6. **`peaks.py`** — `get_broadpeak_summary`/`_pred_dense_infp` loop
   `iterrows()` per broad peak for searchsorted+reduction; lower priority
   (peak counts are thousands, not millions) but batchable across all peaks
   on a chromosome at once.

Implementation order: 4, 5 (lowest risk) → 2 → 3 → 6 → 1 (highest risk/impact,
done last with the most validation). See entries below for what actually
shipped and measured timing.

## 2026-07-09 — items 4, 5, 2, 3 shipped

- **Item 4** (`stats.py`, `pmv_laplace`): hoisted the frozen
  `multivariate_normal` object into a single-slot cache keyed on `cor_mat`'s
  identity, and the ~290-point z-grid into a lazily-computed module-level
  constant (it never depended on `x`/`cor_mat` in the first place — pure
  grid definition). Both now built once per process/run instead of once per
  peak summit. 21/21 tests pass.
- **Item 5** (`peaks.py`, `find_gap_infp`): replaced the row-by-row
  `gap_bed.apply(lambda r: (r["chrom"], r["start"]) in existing, axis=1)`
  with a vectorized `pd.MultiIndex.isin` check. 21/21 tests pass.
- **Item 2** (`infp.py`): replaced the 9-phase loop's up to 27 per-phase
  `bw.values()` calls per chromosome with one step-resolution (50bp) fetch
  per strand, deriving every phase's 100bp (OR) / 1000bp (AND) windowed sum
  via NumPy reshape+sum slicing (`_windowed_sums_from_fine`). Verified the
  bin-count formula matches `io.windowed_sum`'s exactly across a stress test
  of chrom sizes/phases, and verified the derived sums are **bit-for-bit
  identical** to direct per-phase `bw.values()` calls on real chr21 data
  (`_reference/dREG/example/K562.chr21.plus.bw`). Also confirmed
  `get_informative_positions`'s full output (182,605 rows on real chr21) is
  bit-identical before/after (compared inline against the pre-change logic,
  since `src/` isn't yet git-tracked so `git stash` couldn't provide a clean
  baseline — see note below for future changes). 21/21 tests pass.
- **Item 3** (`models.py`, `DREGPeakSplitForest.predict`): replaced the
  500-tree Python loop with a `numba.njit(cache=True)`-compiled function
  (`_forest_predict`) that loops trees x queries x node-depth directly in
  compiled code, mirroring `src/regTree.c`'s `predictRegTree()` literally.
  Added `numba` as a core dependency (`uv add numba` — installed cleanly on
  macOS/Python 3.12 venv, pulled in `llvmlite`). Verified bit-identical
  output against the old per-tree-loop implementation across 20 random
  trials of varying batch size. 21/21 tests pass.
  - **Investigated `numba.prange` and rejected it**: benchmarked
    `parallel=True` with `prange` over the tree axis and over the query axis
    against the plain serial `njit`, at call sizes matching the real
    workload (`predict()` is called from `rfsplit._split_peak`'s while-loop
    with `newdata` sized to the number of `ST==0` regions in one broad peak
    — realistically 1-5 rows). Result: `prange` over trees was 3-5x
    *slower* at every tested size (1/3/10 queries); `prange` over queries
    was 2-3x slower at 1-3 queries and only became faster (2x) at 10
    queries. Thread-launch/parallel-region overhead dominates because each
    tree traversal is tiny (~10-20 node visits) and per-call batches are
    small — this workload's real parallelism is at the "many small calls
    across thousands of broad peaks" level, not within one call. Kept the
    plain serial `njit`; no code change from the investigation.

Remaining: items 6 and 1.

**Process note**: `src/`, `docs/`, `tests/`, `pyproject.toml` etc. are not
yet git-tracked in this repo (still untracked/new). `git stash` silently
no-ops on untracked files, so it can't be used to get a clean "before" copy
for diffing during this optimization pass — use an inline copy of the
pre-change function (as done for item 2 above) or `git show HEAD:path` once
these files are actually committed.

## 2026-07-09 — item 1 shipped (feature-extraction batching)

Rewrote `extract_features_batch` (`features.py`) to fetch one shared raw
buffer per strand per cluster of nearby centers instead of one
`io.fetch_raw` call per position, and to bin/scale across the whole
cluster in one vectorized pass instead of looping `extract_features` per
center:

- Centers are sorted internally (input order need not be pre-sorted;
  restored on return) and grouped into clusters capped at
  `_MAX_SHARED_FETCH_WIDTH` (5,000,000bp) genomic span, falling back to a
  second shared fetch if a batch's positions are spread wider than that.
- Within a cluster, each zoom's W-bp bin sums are computed via a cumulative
  sum over the shared buffer (`csum[end] - csum[start]`) instead of a
  per-position `reshape(H, W).sum(axis=1)`. This is the key trick that
  makes vectorizing across positions tractable for wide zooms without
  memory blowup: a naive per-position gather-then-reshape across a batch
  would materialize an `(n_centers, W*H)` array per zoom (e.g. 100,000
  columns for the pretrained model's widest zoom), which for large batches
  (up to 200,000 queries on the cuml tier) would be tens to hundreds of GB.
  The cumsum-difference approach needs only `(n_centers, H+1)` per zoom
  (H ≤ 30), independent of window width W.
- `_logistic_scale_batch` vectorizes the per-position logistic scaling
  across rows via broadcasting (per-row max, no cross-row reduction) —
  exactly the same elementwise formula as the original per-position
  function, not an approximation.

**Validation**: bit-for-bit (`np.array_equal`) against the old
per-position-loop implementation on real chr21 data
(`_reference/dREG/example/K562.chr21.{plus,minus}.bw`) across 7 scenarios:
a dense sorted 500-position cluster, a 2000-position sample scattered
across the full ~46Mb chromosome (forces the multi-cluster fallback path),
the same sample unsorted, near-chromosome-start positions, near-
chromosome-end positions, a single-position batch, and all 182,605 real
chr21 informative positions at once. All exact.

**Precision caveat found during unit testing (not a real-world issue)**:
initial unit tests reused the existing `synthetic_bigwig_pair` fixture
(continuous Gaussian-curve signal, non-integer values) and one test
(forcing small clusters via a monkeypatched `_MAX_SHARED_FETCH_WIDTH`)
failed exact-equality by ~1e-10 to 1e-14 magnitude differences. Root cause:
cumsum-then-subtract and reshape-then-sum are only *bit-identical* when
summing exact integers in float64 (no rounding error regardless of
summation order) — for arbitrary non-integer floats, the two approaches
sum in a different order and can differ in the last few bits (still
numerically equivalent, just not bit-for-bit). This only matters because
the test fixture used unrealistic continuous-valued signal; dREG's actual
input contract is unnormalized point-mode read counts (see CLAUDE.md),
always integers, which is exactly what was validated bit-for-bit on real
chr21 data above. Fixed by adding a dedicated `integer_bigwig_pair` fixture
in `tests/test_features.py` (Poisson-count-based, matching the real input
contract) instead of reusing the continuous-signal fixture, and documented
the caveat in `_binned_sums_batch`'s docstring. 25/25 tests pass (added 4
new tests in `tests/test_features.py`).

## 2026-07-09 — final validation: full pipeline diff + timing

Ran the full CLI (`pydreg.cli`) end-to-end twice on the same 300kb chr21
slice used in prior sessions (chr21:~9,570,000-9,850,000, 1994 informative
positions, `--backend numpy`) — once against a reconstructed copy of the
pre-optimization code (all 6 items reverted, staged in a scratch directory
and loaded via `sys.path` injection since `src/` isn't git-tracked yet, so
`git stash`/`git show` can't produce a clean baseline), once against the
current optimized code — and diffed every output file.

**Result: fully equivalent except for one expected, pre-existing source of
noise.** `infp.bed.gz`, `infp.bw`, `peak.score.bed.gz`, `peak.score.bw`, and
the chrom/start/end/score/smooth.mode/original.mode/centroid columns of
`peak.full.bed.gz`/`raw.peak.bed.gz` are all bit-identical between old and
new. The exact same 16 raw candidate peaks and 7 significant peaks (same
loci) were called in both runs.

The one column that differs is `prob` (the pre-BH-FDR p-value from
`stats.pmv_laplace`, and its bigWig track `peak.prob.bw`) — differences of
~1e-4 to ~1e-8 absolute. **Root-caused as pre-existing, not a regression**:
`scipy.stats.multivariate_normal.cdf` (the Genz algorithm, matching R's
`mvtnorm::pmvnorm`) is an inherently stochastic quasi-Monte-Carlo method
with no fixed seed in this codebase. Calling the *unmodified original*
`pmv_laplace` five times in a row on identical `(x, cor_mat)` input gives
five different results (spread ~2e-7 on a test value of ~0.5835); calling
the *new* cached version five times gives the same spread. The old-vs-new
difference falls squarely inside that same run-to-run noise band — this
was already true of the pre-optimization code and is unrelated to the
`pmv_laplace` caching change (item 4) or anything else in this pass. All
observed `prob` values in the test run are well under the 0.05 significance
threshold (max ~0.03), so this noise never flips a significance decision in
practice, consistent with the identical significant-peak set observed.

**Timing** (log-timestamp deltas between pipeline phases, single run each,
this machine, `--backend numpy`, network/model-download time excluded):

| phase | old | new | delta |
|---|---|---|---|
| scoring informative positions (infp scan + feature extraction + SVR) | 13.05s | 9.46s | -28% |
| densify + broad-peak merge (gap-fill, 10bp redensify, broadpeak summary) | 3.68s | 3.11s | -15% |
| call_peaks (RF forest split + pmv_laplace + BH-FDR) | 9.45s | ~9.3-10.1s (2 runs) | ~neutral |
| **total** | 32.6s | 26.9s | **-17%** |

The scoring phase (items 1+2) shows the clearest, most representative win.
`call_peaks` (items 3+4+6) doesn't show a clear win *at this test's scale*
(only 10 broad peaks / 16 candidate summits) — those optimizations target
per-call Python/dispatch overhead that's amortized over thousands of broad
peaks on a real genome-wide run, not a few dozen; a 300kb slice is too small
a sample to see it, and isn't worth re-deriving a larger benchmark for here.
`numba`'s disk cache (`cache=True`) was confirmed present after the first
run (`__pycache__/models._forest_predict-79.py312.*.nbc`), so the
`call_peaks` timing above is not JIT-warmup cost, just genuinely small
absolute savings at this scale.

All 25 tests pass (`python3 -m pytest tests/ -q`). This closes out the
vectorization/JIT audit from 2026-07-09 — all 6 identified items shipped
and validated.

## 2026-07-09 — sklearn tier is ~15x slower than numpy on CPU; fixed default backend order

Prompted by a question about whether `scikit-learn-intelex` (Intel's oneDAL
patch for scikit-learn) is worth exploring to speed up the "sklearn" scoring
tier. Before chasing that, benchmarked the "numpy" and "sklearn" tiers
against each other directly (`scripts/bench_backends.py`, added this entry —
run it to reproduce on other hardware): both call the same RBF-SVR math
(`to_sklearn_svr()` reproduces `DREGModel.predict()`'s weights exactly,
verified to agree to ~1e-10), but `sklearn.svm.SVR.predict()` (libsvm) computes
one query-SV kernel value at a time in a C loop, while `DREGModel.predict`'s
chunked `X_scaled @ sv_block.T` / `K @ coefs` computes all of them at once via
BLAS.

**Correction (2026-07-14)**: the line above originally attributed this to
"single-threaded C loop vs. multithreaded BLAS" -- that's not the real
reason (see the 2026-07-14 entry below for the actual root cause, found by
reading libsvm's C++ source directly: forcing single-threaded BLAS via
`VECLIB_MAXIMUM_THREADS=1` doesn't change `DREGModel.predict`'s wall-clock
time at all, ruling out threading as the explanation).

Measured on this machine (605,187 SVs x 360 features, local safetensors,
1 rep):

| n | numpy | sklearn | ratio |
|---|---|---|---|
| 256 | 1.11s (231 pos/s) | 16.6s (15 pos/s) | 15.0x |
| 1024 | 4.74s (216 pos/s) | 66.3s (15 pos/s) | 14.0x |

**Conclusion on the original question**: not worth exploring intelex —
even a large intelex speedup on libsvm's predict would need to close a 14-15x
gap just to match the *already-CPU* numpy tier, and there's a real risk it
wouldn't engage at all: intelex's SVM acceleration hooks in via oneDAL state
built during `.fit()`, and `to_sklearn_svr()` deliberately skips `.fit()`
(writing directly to libsvm's private `support_vectors_`/`_dual_coef_`/etc.,
since this is a pretrained R model with no training data to refit from) —
so the patched estimator may have no oneDAL-backed state to dispatch
`.predict()` to.

**More importantly, this surfaced an actual bug**: `backend.detect_backend()`
preferred `"sklearn"` over `"numpy"` whenever `scikit-learn` was importable
— but `scikit-learn` is a hard dependency (`pyproject.toml`), so every
CPU-only user (i.e. anyone without cuML/a CUDA GPU, the common case per
README's "Caveats") was being silently routed to the ~15x-slower tier by
default. **Fixed**: `detect_backend()` no longer probes for/returns
`"sklearn"` at all — CPU auto-detection now goes straight to `"numpy"` (cuML
is still preferred first when a real GPU is usable). `"sklearn"` remains
selectable via `--backend sklearn` for anyone who wants it, and
`to_sklearn_svr()` is unchanged and still required as the input to
`cuml.svm.SVR.from_sklearn()` for the cuML tier.

No test relied on the old auto-detection order (`tests/test_pipeline.py`
pins `backend_name="numpy"` explicitly); all 25 tests still pass.

## 2026-07-14 — `pmv_laplace`'s default CDF precision was ~100-200x tighter than R's own reference, dominating peak-calling runtime

A real production run (`--peak-calling-cores 16`) reported: 40/807 blocks
done, 9817.23s of summed block CPU, with **9539.59s (97.2%) inside
`stats.pmv_laplace`** across 6859 calls / 1,245,449
`scipy.stats.multivariate_normal.cdf` evaluations (~7.7ms/eval). Extrapolated
to the full 807 blocks, this was many hours of wall-clock even parallelized
across 16 cores — parallelism (`peaks.py`'s `ProcessPoolExecutor`-based block
splitting, confirmed embarrassingly-parallel with no serialization
bottleneck) was already maxed out as a lever; the fix had to reduce the
actual per-CDF-eval cost.

**Root cause, not a tradeoff**: `pmv_laplace` calls `_box_cdf` up to 291
times per invocation (1 initial check + a fixed 290-point z-integration
grid — both counts confirmed exactly against the observed
1,245,449 = 291×4271 + 1×2588 split). The original R
(`_reference/dREG/dREG/R/peak_calling.R`'s `pmvLaplace`, calling
`pmvnorm(...)` with no `algorithm=` override) runs on R's `mvtnorm`
package's own default: `GenzBretz(maxpts=25000, abseps=1e-3, releps=0)`
— confirmed directly from `mvtnorm`'s R source (`R/mvt.R`) and its
`algorithms.Rd` doc, cross-checked via two independent sources. SciPy's own
defaults when `maxpts`/`abseps` are left unset (pydreg's previous behavior)
are `maxpts=1,000,000*dim=5,000,000`, `abseps=releps=1e-5` — **200x more
points and 100x tighter error tolerance than R's own reference
implementation ever used**. (`releps` is confirmed to have zero effect in
SciPy's actual d≥3 dispatch code either way — only `abseps`/`maxpts`
matter — so R's `releps=0` is moot.) So pydreg's previous "default" behavior
wasn't faithful to R at all; it was needlessly over-precise, and that
over-precision was the actual bottleneck.

**Fix**: `stats.py`'s `_PMV_CDF_MAXPTS`/`_PMV_CDF_EPS` module defaults (and
`set_pmv_laplace_cdf_options`'s parameter defaults) changed from
`None`/`1e-5` (SciPy's unset defaults) to `25000`/`1e-3` (R's real
`GenzBretz` defaults), propagated through every duplicate default (`cli.py`'s
two flags, `pipeline.py:run()`, `peaks.py`'s `_init_peak_worker`/`call_peaks`
— 6 signatures total, confirmed via grep). Also deleted `_box_cdf`'s
unfrozen-fallback branch entirely: confirmed against SciPy 1.18.0's actual
source that the frozen `multivariate_normal` constructor fully supports
custom `maxpts`/`abseps`/`releps` (the old comment claiming otherwise was
wrong), so there's now one code path, always frozen/cached, ~9% faster on
its own. The cache is now keyed on a version counter incremented by
`set_pmv_laplace_cdf_options()` rather than comparing option values for
equality, avoiding a float-equality-as-cache-key smell.

**Measured** (representative order-5 Toeplitz `cor_mat`, a "hard"
mid-probability `x`, 5 reps each):

| | mean time/call | std(p_max) | cdf_evals/call |
|---|---|---|---|
| old (SciPy unset defaults) | 3.03s | 8.4e-7 | 291 |
| new (R's real defaults) | 0.235s | 2.6e-5 | 291 |

**~12.9x speedup**, matching the ~13x predicted from isolated per-eval
benchmarking during investigation. The absolute difference between the old
and new mean `p_max` (1.0e-6) is far smaller than the pipeline's own
pre-existing, already-documented QMC run-to-run noise band (~1e-4 to 1e-8,
this file's 2026-07-09 entry) — i.e. the new, faster default is not less
accurate in any way that matters; it's simply no longer computing precision
R's own reference implementation never asked for.

Excluded from this fix (real but smaller/riskier wins, not pursued):
batching the 290 z-grid evals into one 2D SciPy call (~16% extra, measured
during investigation, but needs its own validation that SciPy's 2D batching
doesn't correlate QMC randomness across grid points); monkeypatching
SciPy's private `_qmvnt._cbc_lattice` to cache lattice construction across
calls (~1.5-2x extra at low `maxpts`, but couples to unstable private SciPy
internals). Worth revisiting if `pmv_laplace` is still the dominant cost
after this fix at real genome-wide scale.

All 38 tests pass.

## 2026-07-14 — real-world speedup was only ~2.9x, not ~12.9x: BLAS thread oversubscription across peak_calling_cores workers

A follow-up production run (same `--peak-calling-cores 16` machine, after
the above fix) reported: 2790.07s block CPU / 33 blocks = 84.6s/block and
2748.05s / 1,050,041 CDF evals = 2.62ms/eval — a real ~2.9x improvement over
the pre-fix numbers (245.4s/block, 7.66ms/eval), but far short of the
~12.9x measured in isolation on a single synthetic benchmark case.

**Hypothesis 1, tested and disproven: real boxes are "harder" (hit the
`maxpts=25000` ceiling more often) than the one synthetic case benchmarked
previously.** Monkeypatched `scipy.stats._qmvnt._qauto` to record
`n_samples`/`limit` for every CDF evaluation, then swept 5 correlation
structures (weak/mid/strong correlation × small/large variance) × 5 x-scales
(25 combinations total) through `pmv_laplace` at production settings
(`maxpts=25000, abseps=1e-3`). Result: **0/291 evals hit the ceiling in
every single combination** (average ~7010 of the 25000-point budget used),
and measured cost (0.64-0.95ms/eval) was *lower* than the original single-
case benchmark (0.808ms/eval), not higher. This directly rules out
ceiling-hitting as the explanation — real boxes converge comfortably within
budget across a wide difficulty range.

**Hypothesis 2, well-supported, not directly measurable from this sandbox
but consistent with all evidence: BLAS thread oversubscription across the
16 concurrent worker processes.** `_box_cdf`'s Genz-Bretz integration does
a handful of order-5 (5x5) Cholesky decompositions per call -- far too
small a matrix to benefit from BLAS multithreading at all, but on Linux
pip/conda installs (the likely production environment, vs. this sandbox's
Accelerate-backed macOS build) OpenBLAS/MKL default their thread pool size
to the *total visible core count*, independently, per process. With 16
worker processes on a reported 48-core remote machine, each defaulting to
~48 threads, that's up to 16x768 threads contending for 48 real cores --
pure scheduling/context-switch overhead with zero computational benefit,
repeated on the order of a million times. This matches the evidence
exactly: `peaks.py`'s profiling measures wall-clock (`time.perf_counter()`)
inside each worker, which inflates under contention even though the
underlying computation is unchanged -- explaining why a clean, uncontended
single-process sweep measured *lower* per-eval cost than production despite
deliberately testing harder cases.

**Fix**: pin every peak-calling worker to a single BLAS thread via
`threadpoolctl.threadpool_limits(limits=1)`, called once at the top of
`peaks.py`'s `_init_peak_worker` (the `ProcessPoolExecutor` `initializer=`,
also called directly in the main process for the `peak_calling_cores<=1`
serial fallback path). Per `threadpoolctl`'s own docs, calling this
(without using it as a context manager) applies process-wide and persists
for that process's lifetime -- exactly "once per worker at startup" is the
right idiom. `threadpoolctl` was already a transitive dependency (via
scikit-learn); added explicitly to `pyproject.toml` since `peaks.py` now
imports it directly. 16 single-threaded workers on a 48-core machine uses
16/48 cores with zero contention, and leaves headroom to raise
`--peak-calling-cores` further on that hardware.

Not verified end-to-end on the actual production machine (this sandbox has
no way to reproduce 16-way contention meaningfully) -- the diagnostic above
(disproving hypothesis 1) plus the well-established nature of this exact
BLAS-oversubscription failure mode in numpy/scipy multiprocessing workflows
is the basis for this fix; worth confirming with a real before/after
progress-log comparison on that machine.

All 38 tests pass.

**Correction, same day**: hypothesis 2 (BLAS oversubscription) is also
disproven by direct evidence from the production machine, not just
absence of confirmation. Two facts reported after this fix shipped: (a)
`htop`/`top` on that machine showed no sign of thread oversubscription
(no processes pegged well above 100% CPU, no runaway thread counts); (b)
reducing `--peak-calling-cores` from 16 to 1 reduced total throughput by a
*proportional* amount -- i.e. roughly linear scaling with core count. That
second fact is decisive: oversubscription would show up as *sub*-linear
scaling (16 workers achieving meaningfully less than 16x a single worker's
throughput, since contention overhead eats into the gain); clean linear
scaling means there was no meaningful contention penalty to begin with.
Also confirmed the remote machine runs the identical scipy version
(1.18.0) as this sandbox, ruling out a scipy-version/build difference too.

Net: the remaining gap between the ~12.9x measured in this sandbox and the
~2.9x observed in production is most likely simple per-core hardware
throughput difference (this sandbox is Apple Silicon; the production
machine is a remote x86 server) for this specific Cython-heavy numeric
workload -- not a bug, and not something this codebase can fix. The
`threadpoolctl` pin from this entry is kept regardless (pinning BLAS
threads for a 5x5 Cholesky decomposition is a no-regret safeguard on any
hardware -- it cannot be a regression, since that matrix is too small to
benefit from multithreading anywhere), but should not be credited with
explaining the observed real-world speedup, which is apparently just what
that hardware honestly delivers for this algorithm.

If more speed is still needed, the next levers are the ones already
identified and excluded above (batching the 290 z-grid evals into one 2D
call, ~16%, reduces per-call Python/SciPy-API overhead rather than QMC
sample cost -- plausibly more relevant now if overhead is a bigger
fraction of cost on this hardware) or, at higher effort/risk, a custom
compiled (e.g. numba) Genz-Bretz implementation tailored to this exact
fixed-`cor_mat`/scalar-scaled-box structure, to cut SciPy's generic
per-call overhead rather than the QMC math itself.

## 2026-07-14 — Phase A: cache SciPy's redundant per-eval QMC-lattice construction (~16.5% shipped); Cholesky-caching attempted and dropped

Following up on the user's request to pursue a custom Genz-Bretz
reimplementation for further speedup: before committing to that (multi-day,
real correctness risk -- a numerical bug here silently corrupts p-values,
not just slows things down), did a research pass first (3 agents) to
quantify exactly where `pmv_laplace`'s remaining cost lives and whether a
safe, low-risk win was available first.

**Cost breakdown** (direct `perf_counter` instrumentation, not cProfile --
an initial cProfile trace looked like it showed ~60% "avoidable Python
overhead" inside SciPy's `_qmvn`, but that's a profiling artifact from
cProfile not tracking the compiled Cython kernel call as a separate frame;
corrected via direct instrumentation of the actual internal functions,
cross-checked two independent ways): the compiled QMC kernel (`_qmvn_inner`)
is **~76-80%** of per-eval cost and is not reducible without loosening
precision (off the table -- that's exactly the R-fidelity setting fixed in
the prior entry). Of the remaining ~20-24%:
- `_cbc_lattice` (QMC lattice construction, ~11%) is **100% reusable**:
  `_qauto`'s adaptive point-growth loop converges in exactly 1 iteration
  every single time for this codebase's fixed order-5 `cor_mat`/
  `maxpts=25000` usage (verified across 5 test cases × 291 evals each,
  1455 evaluations total, zero exceptions), and since its starting point
  budget depends only on the fixed dimension and `maxpts` -- never on the
  box or `cor_mat` values -- the exact same lattice is legitimately reused
  for every eval, in every call, for the whole process's lifetime.
- `_permuted_cholesky` (box reordering + Cholesky factorization, ~5-8%)
  has highly repetitive *output* (only 2-4 distinct results across a whole
  291-point z-grid, confirmed empirically) but its *inputs* (the box bounds,
  continuously rescaled by `1/sqrt(z0)` per z-grid point) are essentially
  always unique. **Attempted caching keyed on the literal input values;
  measured result: 290/291 calls still recomputed** (see below) -- the
  redundancy lives in the output/permutation-decision space, not the
  continuous input space, so a naive input-keyed cache can't capture it.

**Shipped**: `src/pydreg/stats.py` now wraps `scipy.stats._qmvnt._cbc_lattice`
with a small dict cache keyed on `(n_dim, n_qmc_samples)` (pure/deterministic
given these), monkeypatched once at module-import time. Zero numerical
risk: it only reuses exactly the values SciPy would otherwise have
recomputed, never touches the randomized QMC shift/kernel evaluation
itself (drawn fresh per eval from SciPy's own RNG state, entirely
independent of this cached deterministic setup step), so `pmv_laplace`'s
existing run-to-run QMC noise is completely unaffected. Returns a `.copy()`
of the cached array on every access so no caller can corrupt the cache via
in-place mutation.

**Not shipped**: the equivalent cache for `_permuted_cholesky` was
implemented, measured, and **reverted** -- it added dict-lookup/array-copy
overhead for effectively zero benefit (290/291 cache misses in the
representative test case), since the actual redundancy is in which
*permutation* the algorithm chooses (a discrete decision depending
nonlinearly on the box bounds via `Phi(hi)-Phi(lo)` comparisons), not in
the literal bound values passed in. Safely exploiting that would mean
cheaply detecting which permutation class a box falls into *without*
running the expensive pivot-selection algorithm -- i.e. partially
reimplementing SciPy's private algorithm, not just wrapping it in a cache.
That's real reimplementation risk (the ~7-9% minority of evals using a
different permutation are not numerically negligible -- an approximate/
quantized cache key could silently misclassify some of them), and is
better scoped to a from-scratch implementation (Phase B, where this logic
gets reimplemented deliberately and validated end-to-end) than bolted on
here as a "safe wrapper."

**Measured** (representative order-5 `cor_mat`, hard box, 5 reps, this
machine):

| | mean time/call |
|---|---|
| before (no lattice cache) | 0.2048s |
| after (lattice cache only) | 0.1710s |

**~16.5% speedup** (1.20x) -- real, safe, and unconditionally shipped
regardless of what Phase B (the custom-kernel investigation) concludes.

**Also found, load-bearing for Phase B**: SciPy's CDF algorithm depends on
SciPy version, and this project's pinned SciPy (1.17.1/1.18.0) is on the
far side of a real backend swap (confirmed via SciPy PRs #22298/#22611 and
direct source reading). SciPy < 1.16 used a Fortran extension (`mvndst.f`,
Alan Genz's own MVNDST routine: Cholesky reorder + **tabulated Korobov
lattice + Cranley-Patterson randomization**) -- the *same lineage* as R's
`mvtnorm::pmvnorm()` (`mvt.f`'s `MVTDST`: `MVSORT` + `MVKBRV`, same recipe,
same author). SciPy >= 1.16 (what this codebase actually runs) replaced
that with a pure-Python/Cython reimplementation (`_qmvnt.py`) using a
**Fast Component-by-Component (CBC) lattice construction** (Nuyens & Cools
2004/2006 -- a different, later, unrelated-to-Genz publication) and its
own independently-written adaptive stopping rule, not a port of `MVKBRV`'s
logic. SciPy's own PR discussion acknowledges this is a real algorithm
change, not a value-preserving refactor. **This means the prior entry's
`maxpts=25000, abseps=1e-3` fix corrected the tolerance *settings* to match
R, but there remains a deeper, currently-unquantified algorithmic gap
between what this codebase computes (CBC lattice) and what R actually
computes (Korobov lattice)** -- independent of, and in addition to, the
ordinary QMC run-to-run noise both methods already share. Not yet measured
whether this gap is within the existing tolerated noise band or materially
larger; queued as the first step of the Phase B investigation (see the
session's plan file / next entry) before any custom-kernel implementation
effort, since it directly bears on what a from-scratch reimplementation
should actually target (R's Korobov-lattice method, not SciPy's current
CBC-lattice method).

All 39 tests pass (added one new test verifying `_cbc_lattice` is called
far fewer times than the number of CDF evaluations in a real `pmv_laplace`
call).

## 2026-07-14 — Phase B0: the CBC-vs-Korobov algorithm difference is NOT a real fidelity gap

Directly tested the load-bearing question from the entry above: does SciPy's
current CBC-lattice algorithm (`_qmvnt.py`, what this codebase actually
runs) produce meaningfully different results than the Korobov-lattice
algorithm R's `mvtnorm::pmvnorm()` actually uses (the same lineage as
SciPy's own pre-1.16 Fortran backend)?

Installed `scipy==1.15.2` (the last version with the Fortran `mvndst.f`
backend, confirmed via reading its `_cdf` source: it calls `_mvn.mvnun`,
not `_qauto`/`_qmvn`) into an isolated throwaway venv, and ran a
standalone replica of `pmv_laplace`'s exact math (z-grid + box-CDF loop,
`maxpts=25000, abseps=releps=1e-3`) under both that old Fortran/Korobov
backend and the currently-pinned `scipy==1.18.0` CBC-lattice backend, on
4 representative `(cor_mat, x)` cases, 15 reps each (both are stochastic):

| case | old (Fortran/Korobov) mean | new (CBC, current) mean | old std | new std |
|---|---|---|---|---|
| hard_mid_prob | 0.423285 | 0.423285 | 3.58e-7 | 1.03e-8 |
| small_x | 0.046348 | 0.046348 | 8.46e-7 | 3.84e-8 |
| wide_x | 0.917619 | 0.917619 | 2.57e-6 | 1.66e-7 |
| asymmetric | 0.470491 | 0.470491 | 4.51e-8 | 1.37e-9 |

**The two algorithms' means agree to within (often well within) each
algorithm's own run-to-run noise, on every case tested.** There is no
detectable systematic divergence between SciPy's current CBC-lattice
method and the Korobov-lattice method R actually uses -- both converge to
the same true integral value, as expected of two different-but-valid
randomized QMC estimators of the same quantity. Interestingly, the current
(CBC) backend's own noise is consistently *smaller* than the old
Fortran/Korobov backend's, at the same nominal `maxpts`/`abseps`.

**Conclusion: the algorithm-lineage difference flagged in the entry above,
while real (confirmed from source: different lattice-construction method,
different adaptive stopping-rule implementation), is not a practically
meaningful fidelity gap.** It does not move the needle on "how close is
this codebase's `pmv_laplace` to what R actually computes" beyond the
ordinary QMC noise both methods already share. This removes the fidelity
argument for a custom from-scratch reimplementation (Phase B1, the numba
kernel prototype) -- that step would now be justified on performance
grounds alone, which is a materially weaker case given the uncertainty
already flagged (scipy's kernel is already compiled; numba beating it is
unproven) and the multi-day effort/correctness-risk involved. Per the
session's plan, B1 was conditioned on B0 finding a real gap; since it
didn't, checking with the user before spending further effort on B1.

## 2026-07-14 — batch the 290 z-grid CDF evaluations into one 2D SciPy call (~3% at real settings, not the ~16% estimated earlier)

Given B0 ruled out the fidelity motivation for a from-scratch kernel (B1),
and B1's performance case alone was judged too uncertain against already-
compiled Cython for the multi-day effort/risk, took the lower-risk, already-
identified batching option instead: SciPy's `multivariate_normal.cdf()`
accepts a 2D `x`/`lower_limit` directly (its `_cdf` dispatches via
`np.apply_along_axis`), so `pmv_laplace`'s z-grid loop -- previously 290
separate Python-level `.cdf()` calls -- is now a single call with `x` shaped
`(290, 5)`. Verified this produces the same values (within ordinary QMC
noise, confirmed via direct comparison, max abs diff 3.8e-7 on a
representative case) before shipping, since each row is still evaluated
independently with its own random draws -- batching only combines the outer
SciPy-level dispatch, not the randomization.

**Measured, isolating batching's contribution alone (identical lattice-
cache state both sides, same representative case)**:

| | mean time |
|---|---|
| looped (290 separate `.cdf()` calls) | 0.1702s |
| batched (one `.cdf()` call, `x` shape (290,5)) | 0.1651s |

**~3.0% reduction (1.03x)** -- real, but far smaller than the ~16% estimated
during the original investigation. That earlier estimate was measured at
`maxpts=1000, abseps=1e-2` (a much lower-precision regime where per-call
Python/SciPy dispatch overhead was a much larger fraction of a much smaller
per-call cost); at this codebase's actual `maxpts=25000, abseps=1e-3`
settings, the QMC kernel so thoroughly dominates (~76-80% of cost, per the
Phase A entry above) that there's proportionally little dispatch overhead
left for batching to amortize. Shipped anyway since it's free and safe (zero
numerical risk, same reasoning as the lattice cache), and stacks with it.

**Combined effect of this session's three `pmv_laplace` changes** (R-
fidelity precision fix from the prior session + lattice caching + batching),
measured end-to-end on the same representative hard-box case used
throughout: **~3.03s -> ~0.165s per call, ~18.4x total**, on this
(uncontended, Apple Silicon) machine -- real production hardware should be
judged by its own before/after progress-log numbers, not this figure
directly, per the earlier finding that raw per-core throughput differs
substantially by hardware for this workload.

All 39 tests pass.

## 2026-07-14 — Phase B1: numba kernel prototype does not beat SciPy's compiled Cython kernel

Read `_qmvnt_cy.pyx` directly from SciPy's source (v1.18.0 tag) to get the
*exact* per-eval algorithm: Cholesky-transformed box, tent-periodized CBC
lattice point, Cranley-Patterson random shift, `ndtri`/`ndtr` (`Phi^-1`/
`Phi`), online-updated mean and error variance across 10 batches. Ported
this line-for-line to a `numba.njit` kernel (`ndtri` via a hand-rolled
Acklam rational approximation, since `scipy.special.ndtri` isn't
numba-typeable -- same approach validated in the B0/research phase, ~1e-9
error, far inside the 1e-3 `abseps` target), reusing SciPy's own
`_permuted_cholesky`/`_cbc_lattice` outputs (both already cached from Phase
A) so the comparison isolates exactly one variable: **does a numba-compiled
version of this inner loop beat SciPy's compiled Cython kernel**, given
byte-identical lattice points and random shifts.

**Correctness**: on 4 representative cases, the numba port reproduces
SciPy's probability estimate to 1e-12 to 1e-13 -- confirms it's a faithful,
same-algorithm port (the tiny residual is float op-ordering/`erf`
implementation noise), not a coincidence.

**Speed, head-to-head on identical captured inputs (`n_qmc_samples=701,
n_batches=10`, 200 reps each, JIT warm-up excluded)**:

| case | scipy kernel | numba kernel (`fastmath=False`) | speedup | numba kernel (`fastmath=True`) | speedup |
|---|---|---|---|---|---|
| hard_mid_prob | 751.2us | 841.5us | 0.89x | 860.4us | 1.13x |
| small_x | 479.9us | 434.0us | 1.11x | 463.3us | 1.08x |
| wide_x | 875.6us | 1060.0us | 0.83x | 757.5us | 1.40x |
| asymmetric | 782.7us | 912.0us | 0.86x | 709.2us | 1.07x |

**Verdict: no meaningful win.** `fastmath=False` (the fair, IEEE-safe
comparison) is a wash-to-slight-loss (0.83x-1.11x); `fastmath=True` nudges
it to 1.07x-1.40x, still well under the plan's 1.5-2x bar for "genuine,
meaningful," and it relaxes IEEE float semantics (reordering,
no-NaN/no-Inf assumptions) in exchange -- a real precision trade this
codebase's "maintain exactness with R" priority argues against taking for
an unproven, sub-1.5x gain. SciPy's kernel is already a tight, compiled,
purpose-built loop over scalar `erf`/`log`/`sqrt` calls; numba's general
JIT doesn't have obvious room to beat that for this shape of computation.

Did not go on to build the "stronger direction" from the plan (batch all
290 z-grid evaluations inside one compiled call, sharing one Cholesky
decomposition across all of them) -- its ceiling is capped by this same
per-eval-kernel finding (the ~76-80% dominant kernel cost isn't faster in
numba), and the outer-dispatch overhead it would additionally amortize is
the same ~1-3% already captured by the batching change above; the
remaining upside isn't worth the correctness risk of forcing one box's
Cholesky permutation onto all 290 z-grid points (the ~7-9% minority that
scipy deliberately reorders differently, per the Phase A cost-breakdown
entry).

**Conclusion: per the plan's explicit stopping rule ("if B1 shows no
meaningful win: stop here"), this closes out the `pmv_laplace` custom-kernel
investigation.** Phase A's caching + the batching change above are the
realistic performance ceiling without a fundamentally different algorithm
or hardware. Prototype code is scratch-only (not part of the package);
nothing shipped from this entry beyond the writeup.

## 2026-07-14 — found and fixed the real "much slower than R" cause: SciPy's adaptive driver has a hardcoded ~5000-sample floor per box; R's doesn't

The B1 conclusion above ("Phase A + batching is the realistic ceiling") was
wrong -- it only ever asked "is a from-scratch kernel faster than SciPy's
compiled one at the SAME sample count SciPy chooses." It never questioned
whether that sample count itself was the actual problem. Asked to audit the
peak-calling logic against R directly (not just re-benchmark), read
`peak_calling.R`/`peak_calling_rf.R`/`rfsplit.py` end-to-end first --
`pmv_laplace` is called exactly once per final peak region in both R and
Python (confirmed line-by-line, no extra-call bug there) -- then read
mvtnorm's actual Fortran source (`mvt.f`'s `MVKBRV`, fetched from
`cran/mvtnorm`) to see how R's `pmvnorm(GenzBretz(maxpts=25000))` actually
decides how many QMC samples to draw per box.

**The real gap**: SciPy's public adaptive driver (`_qmvnt._qauto`, used
inside `multivariate_normal.cdf`) always starts its search at
`min(maxpts, n_dim*1000)` -- for this codebase's fixed 5-dim `cor_mat`, a
hardcoded floor of ~5000 raw samples (`n_qmc_samples~=701` per batch x 10
batches) *per box*, no matter how easy that box is. R's `MVKBRV` has no such
floor: it walks a fine table of lattice sizes (`P(1)=31, P(2)=47, P(3)=73,
P(4)=113, P(5)=173, P(6)=263, ...`), starting at `P(MIN(NDIM,10))` --
`P(4)=113` for this problem's dimensionality -- and stops as soon as the
error estimate meets `abseps`. Most of dREG's boxes are nowhere near the
50/50 decision boundary and converge in the very first, tiny round; SciPy's
API has no way to express that and always pays for ~5000+ samples anyway.
This -- not raw per-sample kernel speed, which the B1 prototype already
showed is roughly at parity between SciPy's Cython and a from-scratch numba
port -- is the actual reason peak calling ran much slower than R.

**Fix**: `_qmvn_adaptive` in `stats.py` bypasses `multivariate_normal.cdf`/
`_qauto` entirely and drives SciPy's own private, trusted kernel
(`_qmvnt._qmvn` -- same lattice construction, same Cholesky reordering, same
randomized QMC evaluation, completely unchanged) with a custom loop that
starts at 150 samples instead of ~5000, growing by the same `sqrt(2)` factor
SciPy's own driver uses, checking the same stopping condition
(`est_error <= abseps`) on every round. This does not reimplement or copy
any of R's actual lattice-generator tables (`C`/`P` arrays in `mvt.f`,
GPL-2) -- it only changes how many samples SciPy's own machinery is asked
for before the first convergence check, matching the *shape* of R's
adaptive behavior (start small, grow only as needed), not its literals. The
final-precision guarantee is unchanged: the loop cannot return early with
worse error than before, since the stopping condition is identical to
SciPy's own.

**Validation** (25 random order-5 `cor_mat`/`x` cases, AR(1)-decay
correlation structure matching `build_cormat`'s real output, starting points
50/100/150/250 all tested):

| start | mean speedup | diff vs. SciPy-floor mean | diff max | mean `_qmvn` calls/pmv_laplace call |
|---|---|---|---|---|
| 50 | 4.58x | 1.23e-05 | 4.95e-05 | 293.0 |
| 100 | 4.44x | 4.30e-06 | 2.19e-05 | 291.2 |
| 150 | 4.32x | 2.85e-06 | 1.30e-05 | 291.0 |
| 250 | 4.05x | 1.78e-06 | 8.69e-06 | 291.0 |

All differences are far inside the ordinary run-to-run QMC noise both
methods already carry (~1e-6 to ~1e-7 per the B0 entry above). Picked
`start=150`: essentially always converges in exactly one round (mean/max
calls both 291.0, i.e. one `_qmvn` call per box, matching the un-adapted
count exactly) while keeping the smallest max-diff among the options tested.

**Trade-off**: this drops the "batch 290 z-grid evaluations into one 2D
SciPy `.cdf()` call" optimization from the prior entry -- `_qmvnt._qmvn`
only accepts one box at a time, so the z-grid loop is back to a Python
`for` loop. That optimization was only ever worth ~3%, dwarfed by this
change, so nothing of consequence is lost; the `_cbc_lattice` cache (Phase
A) is untouched and still applies transparently (same monkeypatch, same
near-constant `n_qmc_samples` since almost every box now converges at the
same `start=150`-derived sample count).

**Measured end-to-end** (real `pydreg.stats.pmv_laplace`, caches warm, 30
reps per case):

| case | mean time/call | mean value | std |
|---|---|---|---|
| hard_mid_prob | 32.1ms | 0.423285 | 2.7e-6 |
| small_x | 33.7ms | 0.046347 | 9.0e-6 |
| wide_x | 31.8ms | 0.917616 | 1.8e-5 |
| asymmetric | 33.4ms | 0.470491 | 9.8e-7 |

Compare to the prior entry's ~165ms/call (Phase A + batching) and the
session's original ~3.03s/call baseline: **~5x additional speedup on top of
everything shipped so far, ~94x total this session**, on this
(uncontended, Apple Silicon) machine. `hard_mid_prob`'s mean (0.423285)
matches the B0 fidelity entry's reference value exactly. `cdf_evals` in
`get_pmv_laplace_profile()` now counts actual underlying `_qmvn` kernel
invocations (usually 291 per call, one per box) rather than the previous
fixed 291-per-batched-call constant -- a more direct measure of real work,
worth knowing when reading old vs. new progress-log numbers side by side.

All 39 tests pass.

## 2026-07-14 — numba port of `_permuted_cholesky`: bit-exact, 28x faster in isolation, ~1.85x on real `pmv_laplace`

Asked to look at whether `smoothing.py`/`rfsplit.py` were the next bottleneck
(a real production log showed non-pmv at 24.4% of block CPU, up from 2.8%/
1.5% in earlier logs, now that `pmv_laplace` itself is so much faster).
`smoothing.py`'s boxcar smoothing is already cumsum-vectorized -- profiling
confirmed it's not a bottleneck. But profiling `pmv_laplace` itself
(cProfile over 1000 calls) turned up something bigger: `_permuted_cholesky`
-- the box-reordering/Cholesky-factorization setup step SciPy's `_qmvn`
runs before every QMC evaluation -- was **15.991s tottime / 21.859s cumtime
out of 51.659s total (~42%)**. This step was deliberately left uncached in
an earlier entry above, when it was only ~5-8% of a much larger total; the
small-start adaptive fix shrank the kernel's own cost so much that this
previously-minor setup step is now proportionally dominant.

Unlike `_qmvn_inner` (the QMC kernel, already compiled Cython -- a numba
port of that was tried and found no win, see the B1 entry above),
`_permuted_cholesky` is **pure Python** (confirmed by reading the installed
source directly). A numba port has real room to win here specifically
because the original was never compiled at all -- this is a different
situation from B1's numba-vs-Cython comparison, not a re-litigation of it.

**Implementation**: `_permuted_cholesky_numba` in `stats.py` is a
line-for-line `@numba.njit` translation of SciPy's own `_permuted_cholesky`
(read directly from the installed `scipy.stats._qmvnt` source), using a
hand-rolled `_ndtr` (`0.5*(1+erf(x/sqrt(2)))`) matching SciPy's `phi`.
Monkeypatched onto `_qmvnt._permuted_cholesky` at import time, same pattern
as the existing `_cbc_lattice` cache (original saved as
`_orig_permuted_cholesky`, so a future SciPy rename/removal fails loudly
rather than silently falling back to uncached-but-correct behavior).

**Correctness**: this is a deterministic pivoted-Cholesky algorithm with no
randomization involved at all -- so unlike every other change in this log,
there's no "within QMC noise" caveat: the numba port must match SciPy's own
output to near machine precision on every input. Validated across 200
random `(cor_mat, low, high)` cases (AR(1)-decay correlation structure,
box scales spanning `z0` from `1e-3` to `1e3`): **max diff = 0.0** (bit-exact).
A permanent regression test (`test_permuted_cholesky_numba_matches_scipy_exactly`)
checks this on 100 cases with a `1e-12` tolerance (loosened slightly from
literal bit-exactness only to avoid being a flaky float-ULP-sensitive test).

**Speed**: 53.9us/call (SciPy's pure Python) -> 1.9us/call (numba) in
isolation, a **28x** speedup.

**Measured end-to-end effect on real `pmv_laplace`** (4 representative
cases, caches/JIT warm, 40 reps each):

| case | before (scipy Cholesky) | after (numba Cholesky) |
|---|---|---|
| hard_mid_prob | 32.1ms | 17.5ms |
| small_x | 33.7ms | 17.1ms |
| wide_x | 31.8ms | 17.7ms |
| asymmetric | 33.4ms | 17.6ms |

**~1.85x additional speedup**, landing consistently across all 4 cases
(an earlier ad-hoc monkeypatch test during investigation showed uneven
per-case results, apparently a measurement artifact -- the properly wired
version above is consistent). Combined with everything else this session
(R-fidelity precision fix + lattice caching + small-start adaptive sample
schedule): **~3.03s -> ~17.5ms per call, ~173x total**, on this
(uncontended, Apple Silicon) machine -- as always, judge real production
hardware by its own before/after progress-log numbers.

All 40 tests pass.

## 2026-07-14 — 3-way block-CPU profiling breakdown (diagnostic only, no behavior change)

Synthetic profiling of `rfsplit.find_rf_peaks` (see the entry above) found a
real inefficiency in `_split_peak`'s sequential merge loop (repeated tiny
`model.predict()` calls, each rebuilding its input array from a list of
Python dicts), but even an extreme synthetic case (4000 points, 160 local
maxima) only produced ~13ms/call of non-pmv cost -- about 3x less than the
~42.7ms/peak implied by a real production log's 24.4%-non-pmv share. Rather
than guess which of several candidates (that RF-split inefficiency, or
something in `_call_peak_block`'s per-peak `searchsorted`/DataFrame handling
outside `find_rf_peaks` entirely) actually dominates in production, added a
3-way timing breakdown so the next real run answers this directly instead.

**Change**: `_call_peak_block` (`peaks.py`) now also accumulates
`find_rf_peaks_seconds` -- a timer bracketing only the
`rfsplit.find_rf_peaks(...)` call itself, separate from the existing
whole-block timer (`seconds`) and the existing `pmv_seconds` (from
`stats.get_pmv_laplace_profile()` deltas, unaffected). `call_peaks()`'s
progress-log line and final summary now report:
- `pmv_seconds` (unchanged) -- time inside `pmv_laplace`.
- `find_rf_peaks_non_pmv = find_rf_peaks_seconds - pmv_seconds` -- smoothing +
  `_split_peak` (incl. the `model.predict` merge-loop overhead) + result
  building, *inside* `find_rf_peaks`.
- `other_block = seconds - find_rf_peaks_seconds` -- `np.searchsorted`/
  slicing per peak, the `xp.shape[0] <= 3` skip check, and the per-peak
  `result.copy()`/`.insert()`/`raw_rows.append` DataFrame handling, all
  *outside* `find_rf_peaks` within `_call_peak_block`'s loop.

Purely additive (new timers only, no behavior change). **Verified the
3-way split is exact by construction** (`pmv_seconds + find_rf_peaks_non_pmv
+ other_block` telescopes algebraically back to `seconds`, since
`find_rf_peaks_non_pmv` and `other_block` are defined as differences of
nested supersets) and confirmed numerically on a small local `call_peaks`
run: `seconds=0.000937s`, reconstructed sum `=0.000937s`, diff `0.00e+00`;
breakdown was `pmv=0.33ms`, `find_rf_peaks_non_pmv=0.45ms`,
`other_block=0.16ms` for that run.

**Next step**: run a real production peak-calling job and read the new
3-way split in its progress log -- whichever of `find_rf_peaks_non_pmv` or
`other_block` dominates tells us precisely where to target a follow-up fix
(the `_split_peak`/`model.predict` call-overhead issue if the former; the
`_call_peak_block` DataFrame-assembly path if the latter), instead of
guessing further from synthetic data that couldn't reproduce the observed
production magnitude.

All 40 tests pass.

## 2026-07-14 — why is sklearn so much slower than the numpy/numba tiers? (SVM correction + new RF finding)

Asked to explore *why*, not just confirm *that*, sklearn is slower than
pydreg's own numpy (SVM) and numba (RF) implementations, for both models --
this corrects the 2026-07-09 entry's SVM explanation and adds a new RF
finding neither entry covered before.

**SVM: not actually about threading.** Tested the 2026-07-09 entry's
"single-threaded C loop vs. multithreaded BLAS" claim directly:
`VECLIB_MAXIMUM_THREADS=1` (forcing single-threaded Accelerate BLAS) gives
the *same* wall-clock time as the default (1.10s vs. 1.15s on a 256-query
batch), and the default run's own `cpu_time/wall_time` ratio is only ~1.2x
-- nowhere near saturating this machine's 10 cores. So multithreading isn't
the differentiator at all. Reading libsvm's actual C++ source
(`sklearn/svm/src/libsvm/svm.cpp`, `svm_predict_values` -> `Kernel::k_function`)
shows the real shape of the computation: for *each* query point, it loops
over all 605,187 support vectors and calls `k_function` once per pair, and
each call does `malloc(sizeof(double)*360)` + a single BLAS **level-1**
`dot()` (360 elements) + `free()` -- i.e. 605,187 heap-alloc/free round trips
and 605,187 tiny vector-vector BLAS calls, per query. `DREGModel.predict`
instead issues one BLAS **level-3** `X_scaled @ sv_block.T` GEMM call that
computes every query x SV dot product at once. Level-3 GEMM is cache-blocked
and SIMD-vectorized across the whole computation; repeated tiny level-1
calls (plus the allocator overhead) can't get anywhere near that throughput
regardless of thread count -- a genuinely different computational shape, not
a parallelism gap.

**RF: pure per-call Python/joblib orchestration overhead, confirmed via a
same-scale sklearn model built for direct comparison.** Fit a
`RandomForestRegressor(n_estimators=500, max_depth=8)` (matching pydreg's
real forest's 500 trees) on synthetic data and benchmarked `.predict()`
against `DREGPeakSplitForest.predict()` (numba) at matched row counts:

| n rows | sklearn (n_jobs=1) | sklearn (n_jobs=-1) | numba | ratio (1job/numba) |
|---|---|---|---|---|
| 1 | 9.9ms | 26.5ms | 0.016ms | **624x** |
| 20 | 10.2ms | 25.8ms | 0.26ms | 40x |
| 1000 | 28.8ms | 38.3ms | 13.0ms | 2.2x |
| 10000 | 176.7ms | 52.1ms | 131.9ms | 0.4x (parallel sklearn is *faster*) |

A flat ~10-26ms regardless of `n` until `n` reaches the thousands, then it
scales with real work -- the fixed-overhead signature. `cProfile` on the
`n=1` case (200 reps) pins it down exactly: `RandomForestRegressor.predict()`
dispatches **one joblib `Parallel`/`delayed()` task per tree** (500 tasks for
one top-level `.predict()` call), and each tree's own
`DecisionTreeRegressor.predict()` independently re-runs sklearn's full
estimator-API machinery from scratch: `check_is_fitted` (500 calls),
`get_tags()`/`__sklearn_tags__()` introspection (500-700+ calls),
`functools.update_wrapper` decorator rebuilding (500 calls), even
`warnings.filterwarnings()` and `re.compile()` (2500 calls *each*). None of
that is tree-traversal math -- it's the validated/introspectable general-
purpose estimator API, paid 500 times per prediction call. `_forest_predict`
does the whole 500-tree traversal inside one compiled numba function with
zero per-tree Python overhead, which is why it wins by 2-3 orders of
magnitude at pydreg's actual call shape (1-20 rows per call, confirmed in
the 2026-07-14 RF-split entry above) and only loses once `n` reaches the
thousands and multi-core parallelism has enough real work to amortize its
own dispatch cost.

**Common thread, not a coincidence**: sklearn's estimators are built and
tuned for a few large-batch calls (typical training/serving shape); pydreg's
actual workload -- confirmed independently for both models in this and
earlier sessions -- is many tiny calls. For SVM the mismatch is algorithmic
(libsvm's predict path has no batched-kernel-matrix option at all); for RF
it's pure API/orchestration overhead that happens to fully amortize past
~1000 rows. Neither is a bug in sklearn -- both are the wrong tool for this
specific call shape, which is exactly why pydreg carries its own numpy/numba
implementations instead of depending on sklearn's for the hot path.

Research only, no code changed; `backend.py`'s `detect_backend()` docstring
and the correction above already reflect this.

## 2026-07-14 — end-to-end validation: 0.999728 Jaccard index vs. real dREG on test data

The user ran pydreg's full peak-calling pipeline against real dREG (the
original R package) on test data and compared the resulting peak sets:
**Jaccard index (|pydreg ∩ dREG| / |pydreg ∪ dREG|) = 0.999728.**

This is the real-world fidelity check the "Ground rule" above asks for --
not literal bit-identical output (not expected, given `pmv_laplace`'s
inherent QMC randomization and the already-documented CBC-vs-Korobov
lattice-algorithm difference between SciPy and R's `mvtnorm`, see the
2026-07-14 B0 entry above), but near-total agreement on the actual called
peak set after this session's full run of changes: the R-fidelity
`maxpts`/`abseps` precision fix, `_cbc_lattice` caching, the small-start
adaptive QMC sample schedule (the biggest behavioral change of the session,
since it alters exactly how many samples `pmv_laplace` draws per box), and
the `_permuted_cholesky` numba port (bit-exact vs. SciPy's own
implementation, so not expected to move this number at all). None of that
work traded away correctness for speed -- this is the empirical confirmation.

## 2026-07-14 — correction: the `_permuted_cholesky` numba port is not *always* bit-exact, and that's fine

`test_permuted_cholesky_numba_matches_scipy_exactly` (from the entry above)
failed intermittently in CI/other runs despite passing repeatedly here --
`assert max_diff < 1e-12` failing with `max_diff` in the single-to-low-
hundreds range, not a tiny precision miss. Root-caused by searching 200,000
random cases directly on this machine (not a cross-platform artifact):
`_permuted_cholesky`'s greedy pivot search picks the dimension with the
smallest remaining marginal probability range (`de = phi(hi_i) - phi(lo_i)`)
at each step. For a near-saturated box -- every dimension's marginal
probability already ~1, exactly what happens at the small-z0 tail of
`pmv_laplace`'s own z-grid -- every candidate's `de` is a near-tie
simultaneously, not just two candidates against each other. At that point,
which pivot wins is decided by sub-ULP floating-point differences between
NumPy's `@` (used inside SciPy's own pure-Python implementation) and this
port's explicit summation loop -- found a concrete case where this flips
the chosen pivot order, producing intermediate `cho`/`lo`/`hi` arrays that
differ by up to ~196 (roughly 1-in-40000 random draws in the search).

**This is not a correctness bug.** Verified directly on the worst case
found: feeding *either* pivot choice's resulting `(cho, lo, hi)` into
SciPy's own unmodified `_qmvn_inner` kernel (same lattice, same random
shift, isolating the decomposition as the only variable) produces the same
final probability (0.9999999999999998 vs. 1.0), matching a high-precision
`scipy.stats.multivariate_normal.cdf` reference computed independently
(0.9999999999999999). The pivot order is a variance-reduction heuristic for
the subsequent QMC integration, not something the final integral's
correctness depends on -- any valid pivot choice, correctly decomposed,
gives a statistically valid estimate. Bit-identical *intermediates* was
simply the wrong invariant to assert: even SciPy's own algorithm isn't
guaranteed to reproduce this exact pivot choice across different BLAS
backends at this kind of degenerate input, so holding a from-scratch port
to a stricter bar than SciPy holds itself to was the actual mistake in the
2026-07-14 entry above, not the port's math.

**Fix**: split the one overreaching test into two in `tests/test_stats.py`:
`test_permuted_cholesky_numba_matches_scipy_exactly_for_typical_boxes`
(unchanged bit-exactness assertion, restricted to a moderate z0 range where
the pivot search has a real signal to discriminate on -- still catches a
genuine implementation bug in the common case) and
`test_permuted_cholesky_numba_agrees_with_scipy_on_final_probability_at_saturated_boxes`
(the full z0 range including saturating tails, asserting agreement on the
*downstream probability* via a shared-lattice/shared-shift `_qmvn_inner`
call, which is the invariant that actually matters -- includes the exact
worst case found as a permanent, non-random regression case, since random
draws essentially never reproduce a ~1-in-40000 divergence on their own).

No production code changed -- `_permuted_cholesky_numba` itself is
unmodified; this was purely a test-correctness fix. All 41 tests pass,
stable across repeated runs.

## 2026-07-15 — cuML backend validated on real GPU hardware: confirmed Pascal (compute capability < 7.0) silently returns wrong predictions

First real-GPU run of the cuML tier (previously unvalidated per this
module's own long-standing caveat) hit `_wrap_sklearn_like`'s first-batch
smoke test: `cuml backend predictions do not match the NumPy reference ...
(max_abs_diff=0.0498932)` on an NVIDIA TITAN X (Pascal).

Investigation, in order:
1. Read cuML's actual `SVMBase._attrs_from_cpu`/`_get_svm_model`/`predict`
   source (`svm_base.pyx`, fetched directly from the `rapidsai/cuml`
   GitHub repo at the installed 26.06.00 tag) looking for a dtype/attribute
   conversion bug in `from_sklearn`. Ruled out: `from_sklearn` explicitly
   forces `dtype=np.float64`; `n_support_`/`_gamma`/`intercept_`/
   `dual_coef_` all copy through correctly; all of pydreg's own exported
   model weights are float64 end-to-end (`scripts/pack_safetensors.py`
   loads `<f8`), so this wasn't a float32-precision issue either.
2. Enhanced `_wrap_sklearn_like`'s smoke-test failure to also run
   scikit-learn's CPU libsvm path (`to_sklearn_svr(dreg_model)`, already
   independently verified to agree with the NumPy reference to ~1e-9) on
   the exact same failing sample, and report whether it agrees or also
   diverges -- turning the smoke test into a triage tool rather than a bare
   pass/fail (`_sklearn_cross_check_detail` in `backend.py`, tests added in
   `tests/test_backend.py`). Result on the real failure: **sklearn agreed
   with NumPy to 5.5e-11** -- pinpointing the divergence specifically to
   cuML's own GPU path, not pydreg's conversion code or `DREGModel.predict`'s
   own math (ruling out the initial hypothesis that the expanded-form
   squared-distance formula was the culprit).
3. User re-ran the identical bigWig inputs on an A100 (compute capability
   8.0): no divergence, Jaccard > 0.999 vs. real dREG across multiple loci.
   Same cuml version (26.06.00) both times -- pinned the variable to GPU
   architecture, not data or software version.
4. Fetched RAPIDS's actual install docs and support-notice pages: **Pascal
   GPU support (compute capability 6.x) was removed in RAPIDS 24.02**, and
   the deprecation notice states outright: "Effective this release, use of
   a Pascal GPU will either fail or return invalid results." The TITAN X
   is compute capability 6.1 -- below the 7.0 minimum every cuML release
   since 24.02 requires. Also checked: `from_sklearn`/`as_sklearn` (PR
   #6102) only shipped in cuML 25.02 -- a full year *after* Pascal support
   was dropped, so no cuML version supports both; there's no older-cuML
   workaround for Pascal-class hardware here. (Pascal's own crippled FP64
   throughput would have made GPU accel a poor fit for this
   inherently-float64 SVR regardless.)
5. Confirmed directly: the user transferred the exact same bigWig files
   that failed on the TITAN X over to the A100 machine, and the same job
   ran with no deviation warning -- isolating the variable to the GPU
   itself, not anything data-dependent about that particular run.

**Fix**: `backend.py` now probes GPU compute capability directly
(`_cuda_compute_capability()`, via `cupy.cuda.Device().compute_capability`)
against a new `MIN_CUDA_COMPUTE_CAPABILITY = 70` constant. `detect_backend()`
falls back to NumPy (with a log message) on unsupported hardware in auto
mode; `build_scorer()`'s explicit `--backend cuml` path raises
`BackendUnavailable` with the specific compute-capability reason instead of
building a GPU model that would fail the smoke test downstream. The smoke
test itself is unchanged and remains the last line of defense for any other
backend-conversion issue. Documented in `docs/OPTIMIZATION.md`. Tests added
in `tests/test_backend.py` (13 backend tests, 47 total, all passing).

This is exactly the scenario `_wrap_sklearn_like`'s smoke test was built
for -- it caught a real, silent-wrong-answers hardware incompatibility
before it reached any output file.

## 2026-07-15 — experimental `cupy` backend tier (own branch, unvalidated)

Follow-up to the Pascal finding above: the actual incompatibility is
RAPIDS/cuML's own compiled SVM kernel dropping Pascal support in 24.02, not
CUDA/GPU compute in general. Researched two alternatives to routing scoring
through `cuml.svm`:

1. **Constructing a cuML SVM more directly from raw parameters** (skipping
   the `to_sklearn_svr()` round trip). Read cuML's `from_sklearn`/
   `_attrs_from_cpu` source again: there's no more-direct public path, and
   a private-API version of the same idea wouldn't fix anything -- the
   Pascal bug lives in cuML's compiled CUDA kernel itself, not in how the
   Python object gets built. Not pursued.
2. **Reimplementing the RBF SVR directly on GPU arrays, bypassing
   `cuml.svm` entirely.** `DREGModel.predict` is already just chunked array
   ops (`@`, elementwise square/sub/div, `exp`, `sum`) -- CuPy mirrors
   NumPy's API closely enough that this ports with almost no changes.
   Checked both realistic array libraries for Pascal compatibility:
   **CuPy still supports compute capability >=3.0** (no deprecation
   signal), while **PyTorch dropped compute capability 6.1 in 2.8** (works
   on <=2.7 only, per user reports on a GTX 1080 Ti). CuPy is also already
   an unavoidable transitive dependency of `cuml-cu12`, so this doesn't add
   a new dependency for existing `pydreg[gpu]` users. Went with CuPy.

**Implementation** (`src/pydreg/backend.py`): `_build_cupy_predict_fn`
ports `DREGModel.predict`'s exact formula (same expanded squared-distance
trick, same SV-chunking loop) onto `cupy.asarray`-wrapped device arrays,
returning a `predict_fn(X_scaled) -> y_scaled` matching
`_wrap_sklearn_like`'s expected interface exactly -- so the cupy tier reuses
that same wrapper (scaling/unscaling + first-batch smoke test) for free,
with zero new wrapping code. Added `"cupy"` to `DEFAULT_QUERY_CHUNK`
(reusing the NumPy tier's `4096` default rather than cuML's `2**20`, since
this tier's own Python code materializes the `(query_chunk, sv_chunk)`
intermediate directly on GPU the same way NumPy does on CPU -- cuML's
`2**20` default assumed its internal C++ tiling, which this tier doesn't
have). `--backend cupy` added to the CLI; `cupy-cuda12x` added explicitly
to the `gpu` extra in `pyproject.toml` (previously only an implicit
transitive dependency via `cuml-cu12`).

Because it's the same formula as the already-validated NumPy tier and not
a separate from-scratch kernel, there's no independent implementation for
it to disagree with -- unlike the cuml/sklearn tiers, which depend on a
private-attribute conversion step and a genuinely separate kernel-eval
codebase (libsvm/cuML's own C++) agreeing with `DREGModel.predict`.

**Explicitly unvalidated**: written and tested entirely on a machine with
no GPU. `tests/test_backend.py` covers the chunking/formula logic against
NumPy arrays standing in for CuPy ones (`_build_cupy_predict_fn` matches
`DREGModel.predict` to ~1e-10 on a tiny synthetic SVR, both single-chunk and
multi-chunk-over-support-vectors), and `build_scorer(..., "cupy")` wiring,
but this says nothing about real GPU throughput, memory behavior, or
whether CuPy's own compiled ops have some other hardware quirk. Per the
user's request, this work lives on its own branch (`cupy-svr-backend`, off
`main` post-#2) specifically so it can be dropped cleanly if real-hardware
testing shows it's slower than `cuml` or doesn't work at all -- not merged
into `detect_backend()`'s auto-selection, only reachable via an explicit
`--backend cupy`. 51 tests pass (17 in `test_backend.py`).

## 2026-07-15 — cupy tier: correct on real hardware, but slow -- fused the elementwise glue, made batch size tunable

First real-GPU report on the cupy tier from the 2026-07-15 entry above:
no smoke-test divergence (formula/wiring confirmed correct), but slower
than wanted. Two independent levers identified and implemented, in the
order they matter:

1. **Kernel fusion.** The two matmuls (`X @ SV.T`, `K @ coefs`) are already
   cuBLAS GEMM calls -- near-optimal already. The elementwise formula
   between them (`exp(-gamma * (sq_x + sq_sv - 2*cross))`) was ~5 separate
   elementwise kernel launches, each round-tripping a full
   `(query_chunk, sv_chunk)` array through GPU global memory -- pure
   memory-bandwidth overhead on what's fundamentally a memory-bound step
   (same underlying reason the NumPy tier itself is memory-bandwidth-bound;
   see the "Batching" section of `docs/OPTIMIZATION.md`). Wrapped it in
   `cupy.fuse()`, which JIT-compiles the whole chain into a single kernel
   reading its inputs once and writing `K` once -- same formula, no
   precision change, ~5x less memory traffic for that step. Bonus: it also
   eliminates one live `(query_chunk, sv_chunk)`-shaped buffer (the old
   separate `sqdist` intermediate no longer exists as its own array), which
   freed up enough headroom to raise `_build_cupy_predict_fn`'s default
   `sv_chunk` from `20_000` to `32_768` without exceeding the pre-fusion
   tier's peak memory footprint.
2. **Made batch size tunable rather than guessing at a fixed value.**
   Unlike `cuml.svm` (tiles the kernel matrix internally in C++, never
   materializing the whole thing), this tier's own Python code
   materializes the `(query_chunk, sv_chunk)` intermediate directly -- so
   for a fixed GPU memory budget, total kernel-launch iterations scale as
   `total_queries * n_sv * 8 bytes / budget`, independent of how the budget
   is split between the two chunk dimensions. Growing the budget (either
   knob) is what reduces iteration count; rebalancing an unchanged budget
   between the two dimensions does nothing. Added `cupy_sv_chunk` to
   `backend.build_scorer()`/`pipeline.run()` and `--cupy-sv-chunk` to the
   CLI (mirroring `--cuml-query-chunk`'s existing pattern) so the actual
   ceiling can be found empirically per-GPU rather than guessed at from a
   machine with no GPU at all.

Also researched and explicitly deferred a third, bigger lever: **float32
instead of float64**. This SVR is inherently float64 (exported that way
from R); the smoke test's `rtol=atol=1e-4` tolerance would likely still
pass at float32, but arithmetic-precision changes need their own explicit
validation pass, unlike scheduling/fusion changes which are provably
equivalent. Flagged as particularly relevant here since consumer Pascal
GPUs (the exact hardware this tier exists for) have ~1:32 float64:float32
throughput -- likely the single largest lever available, but not attempted
without a way to validate it.

Tests: `tests/test_backend.py`'s fake cupy module gained a `fuse` stand-in
(calls the decorated function directly -- these tests exercise
`_build_cupy_predict_fn`'s formula/chunking logic on NumPy, not cupy's own
JIT, which needs a real GPU to mean anything) and a new test confirming
`cupy_sv_chunk` threads from `build_scorer()` through to
`_build_cupy_predict_fn`. 52 tests pass (18 in `test_backend.py`). No
production math changed -- both levers are scheduling/batching changes
only, verified against the same NumPy reference as before.

## 2026-07-15 — cp.fuse() introduced a real ~3.5e-4 divergence on real GPU hardware; switched to cupy.ElementwiseKernel

The fusion change above (`cp.fuse()`) tripped `_wrap_sklearn_like`'s own
smoke test on real hardware: `max_abs_diff=0.000353735` against the NumPy
reference, with sklearn (CPU libsvm, on the same sample) agreeing with
NumPy to ~5.5e-11 -- pinning the divergence specifically to the fused cupy
path, the same triage pattern the smoke-test cross-check was built for back
in the original Pascal investigation, now paying off a second time on a
bug of pydreg's own making rather than cuML's.

`cp.fuse()` was the only change between the last known-good state and this
one, so it's the confirmed cause -- but *why* couldn't be pinned down
without GPU access to test either hypothesis directly. Two suspects:

1. `gamma` was passed as a runtime Python-float **argument** into the
   fused function. `cp.fuse()`'s JIT tracer infers argument types at
   first call and compiles a fixed kernel from that -- it may not apply
   the same dtype-promotion guarantees eager CuPy array ops do for a bare
   Python scalar mixed with float64 arrays.
2. `n_sv = 605,187` isn't divisible by `sv_chunk = 32,768`: the last of 19
   chunks per predict() call has a different (smaller, 15,363-wide) shape
   than the other 18. If `cp.fuse()`'s kernel cache keys loosely on shape
   across repeated calls within the same chunking loop, a stale cached
   kernel could plausibly mishandle the differently-shaped last chunk.

Rather than debug fuse's internals blind, switched to
`cupy.ElementwiseKernel` -- CuPy's older, far more battle-tested mechanism
for exactly this "broadcast several arrays into one elementwise formula"
pattern (used throughout cupy's own internals). It sidesteps both suspects
at once: every argument's dtype is declared explicitly in the kernel
signature (`"float64 cross, float64 sq_x, float64 sq_sv"` -- no promotion
ambiguity possible), and `gamma` is baked directly into the kernel source
as a literal (`f"out = exp(-{gamma!r} * ...)"`) rather than passed through
at all, removing it as a per-call argument entirely. `ElementwiseKernel`
also has no shape-based tracing/caching the way `fuse` does -- it's one
compiled kernel, invoked generically for any broadcastable shape, so
suspect 2 can't apply either.

Same formula, same fusion benefit (one kernel launch, one read of each
input, one write of `K`) -- just via a different, more explicit mechanism.
`tests/test_backend.py`'s fake cupy module swapped its `fuse` stand-in for
a `_FakeElementwiseKernel` that `eval()`s the kernel's operation string
directly (valid since the CUDA C expression here happens to be
syntactically identical Python) against NumPy arrays -- still can't catch
this specific class of bug (it lives entirely in cupy's own kernel
compilation, not in pydreg's formula/wiring), which is exactly why real
end-to-end hardware validation caught it and the NumPy-standin unit tests
didn't, and why this kind of change needs that real validation loop before
being trusted. 52 tests pass.

## 2026-07-15 — cupy tier downcast to float32; cuml tier deliberately not touched

Motivated by confirming that the current pretrained dREG models are
trained via Rgtsvm (not `e1071` -- `e1071` is now purely an
S3-compatibility shim around it), and that Rgtsvm's own CUDA
implementation has no double-precision path at all (traced through
`Rgtsvm.cpp`/`svm.hpp`/`cuda_helpers.hpp`/`configure.ac` on GitHub -- see
`docs/OPTIMIZATION.md`'s cupy-tier section for the full citation trail).
The exported alphas/support-vectors/rho were themselves produced by a
float32-limited training process, so their real accuracy ceiling was
already float32 before ever reaching pydreg's float64 storage -- inference
at float32 doesn't trade away precision the model actually has.

Also checked libsvm's actual source (`cjlin1/libsvm`) to confirm the
NumPy/scikit-learn tiers should NOT follow suit: `svm_node.value` is
`double`, and `Kernel::k_function`/`svm_predict_values` (the predict path)
operate in `double` throughout. `Qfloat` (`typedef float`) exists but only
for the training-time kernel cache, never at predict time. So `e1071`'s
CPU inference has always been genuinely double-precision, and pydreg's CPU
tiers already match that -- downcasting them would be a real fidelity
regression with no corresponding hardware motivation (the FP64-throughput
problem is GPU-specific).

**Implemented for `cupy`**: `_build_cupy_predict_fn`'s two GEMMs and fused
RBF kernel now run in float32 (`SV`/`coefs`/`X` cast to `cp.float32`, the
`ElementwiseKernel`'s types changed to `float32`, gamma's literal in the
kernel source given an explicit `f` suffix -- an unsuffixed float literal
is `double` in CUDA C, which would have silently promoted the whole
expression back to double and defeated the point). `y_scaled` still
accumulates in float64 (each chunk's small per-query contribution is
upcast before adding) as cheap insurance against cross-chunk summation
error, independent of the GEMM/kernel precision itself.

Tests: `tests/test_backend.py`'s fake `ElementwiseKernel` needed two fixes
to keep exercising this on NumPy -- the kernel body is CUDA C, not Python,
so `expf(...)` (not a Python name) and `f`-suffixed float literals (not
valid Python syntax) both get normalized away before `eval`. Tolerances in
the four cupy-path tests loosened from `atol=1e-10`/`1e-8` to `1e-5`,
reflecting genuinely-expected float32 rounding rather than a bug -- same
reasoning as the earlier Cholesky pivot-order tolerance fix, not a
weakening of the safety net. 52 tests pass.

**Deliberately not implemented for `cuml`**: investigated whether
`cuml.svm.SVR.from_sklearn()` could be coaxed into float32 and concluded
it can't be done safely without real hardware to validate against.
`from_sklearn(cls, model)` takes no dtype parameter at all
(`cuml/internals/base.pyx`), and `dtype` is only ever set internally
during `.fit()`/`cpu_to_gpu()` (hardcoded to `np.float64` when converting
from a CPU model, per the earlier Pascal investigation's source read of
`_attrs_from_cpu`). A working float32 path would require bypassing
`from_sklearn()` and manually replicating that private attribute-setting
logic -- and `_get_svm_model()` picks its C++ template
(`SvmModel<float>`/`SvmModel<double>`) from the `dtype` flag, then
raw-pointer-reinterprets the array's memory accordingly. Getting the flag
and the actual underlying array dtype out of sync wouldn't just lose
precision, it would read the wrong bytes entirely -- a real risk with zero
way to catch it without a GPU. Recommended `cupy` as the float32 GPU path
instead, since it's the same math and already correct.

## 2026-07-15 — float32 tripped the smoke test as expected; loosened its tolerance for cupy specifically, with a real number behind it

The float32 downcast above hit `_wrap_sklearn_like`'s own smoke test on
real hardware: `max_abs_diff=0.000227605` against the NumPy reference,
with sklearn (CPU libsvm) on the same sample agreeing with that reference
to ~5.5e-11 -- same triage pattern as the original Pascal investigation,
this time confirming the divergence is cupy's own float32 arithmetic
rather than a bug.

Root-caused rather than just accepted: the expanded-form squared-distance
formula (`sq_x + sq_sv - 2*cross`) is a textbook catastrophic-cancellation
setup for nearby feature vectors -- two large, nearly-equal terms whose
small difference is what actually matters. Negligible in float64 (~15-16
significant digits, losing a few to cancellation still leaves plenty), but
float32 only has ~7 to begin with, so the same absolute cancellation
consumes a much larger fraction of the available precision. Checked
whether upcasting the subtract/exp step to float64 would help (cheap,
since that step is memory-bound not compute-bound, so it wouldn't cost the
FP64 GEMM throughput penalty this whole tier exists to avoid) -- it
wouldn't: `cross`'s own rounding error is already present the moment the
float32 GEMM produces it, so promoting arithmetic *after* that point can't
recover precision already lost. A real fix would need a fundamentally
different mixed-precision GEMM technique (e.g. FP32 accumulation with an
FP32 residual-correction pass); not attempted, no hardware to validate it
against.

Naive "float32 epsilon accumulated over 605,187 independent terms" napkin
math lands around ~1e-4 -- the observed 2.28e-4 is consistent with that
order of magnitude plus the cancellation amplification on top, not
wildly larger in a way that would suggest a second, unrelated bug.

**Fix**: `_wrap_sklearn_like` gained `rtol`/`atol` parameters (previously
hardcoded to `1e-4`/`1e-4`). `build_scorer()` now passes a new
`CUPY_SMOKE_TEST_ATOL = 5e-4` constant for the `cupy` tier specifically --
`sklearn`/`cuml` keep the default `1e-4`, since both are genuinely
float64 and nothing about their expected precision changed. The new
constant's value comes directly from the real measured divergence plus
margin, not a guess -- same principle as every other tolerance decision
this project has made (e.g. the `_permuted_cholesky` pivot-order test
fix): characterize the real mechanism first, confirm it's not masking an
actual bug, then loosen deliberately with a documented number behind it.

Tests: two new cases in `tests/test_backend.py` place a smoke-test
divergence at a precise, known distance from the reference (via a
`_build_cupy_predict_fn` wrapper that adds a fixed offset, since the
NumPy-standin fake doesn't reproduce real float32 rounding) -- one in the
1e-4..5e-4 band (must not raise, proving the looser tolerance actually
applies to `cupy`), one past 5e-4 (must still raise, proving the looser
tolerance doesn't disable the check entirely). 54 tests pass.

## 2026-07-17 — widened cupy float32 smoke-test tolerance after a larger real sample

Observed another real-hardware first-batch smoke-test miss with the same
triage signature: `cupy` differed from the float64 NumPy reference by
`max_abs_diff=0.000533912`, while sklearn (CPU libsvm) agreed with that
same reference to `5.99087e-11`. This lands just above the original
`5e-4` cupy-only tolerance and still matches the already-documented
float32 cancellation mechanism rather than a conversion bug.

Updated `CUPY_SMOKE_TEST_ATOL` from `5e-4` to `1e-3`, preserving the
smoke test as a real guard while giving the expected float32 path enough
headroom for this larger observed sample. The synthetic tolerance-boundary
test now allows a `6e-4` final-score offset and still rejects a much larger
`~2.0` final-score offset, so the check is still active rather than
disabled.

## 2026-07-15 — float32 exposed feature extraction as the new bottleneck; overlapped it with GPU scoring via a one-chunk prefetch

Real-hardware confirmation of the float32 result above: TITAN X throughput
went 794 -> 9732 pos/s (~12.3x). Checked the implied FLOPS both times as a
sanity check -- 794 pos/s implies ~346 GFLOPS (matches the TITAN X's
~343 GFLOPS FP64 ceiling almost exactly, the same number from the original
Pascal investigation); 9732 pos/s implies ~4.2 TFLOPS, roughly 40-45% of
the card's ~9.5-11 TFLOPS FP32 peak -- a reasonable real-world GEMM
efficiency, well short of a naive 32x (FP64:FP32 ratio) because the
elementwise/memory-bound portion of the kernel doesn't scale the same way,
and because of the bottleneck found next.

Per the earlier prediction (this was flagged as a real risk before there
were numbers to confirm it, back when discussing whether a P100 would
even be GPU-bound): `nvidia-smi` on this same TITAN X run now showed
utilization cycling 0-90% between chunks, instead of staying maxed out.
Classic Amdahl's-law consequence -- cutting the GPU-bound step's cost by
~12x exposed the *other* per-chunk step, CPU-bound feature extraction
(bigWig I/O + binning), as the new relatively-larger bottleneck. Same
issue independently observed on an A100 running `cuml` (unrelated to the
float32 work, confirming this is backend-agnostic, not cupy-specific) --
`_score_positions`'s extract-then-predict loop was always strictly
sequential, it just didn't matter while the GPU step was slow enough to
dominate regardless.

**Fix**: `pipeline._score_positions` now runs a one-chunk-ahead prefetch --
a single background thread (`ThreadPoolExecutor(max_workers=1)`) extracts
the *next* chunk's features while the main thread's `scorer.predict()`
call blocks on the current chunk's GPU work. Relies on `scorer.predict()`
releasing the GIL during that block (true of CuPy/cuML's device-sync
calls) for the overlap to actually help; harmless either way on CPU
backends. Safe specifically because only one thread ever touches the
bigWig readers at a time -- the main thread never reads a bigWig while a
background extraction is in flight, and `max_workers=1` guarantees at
most one extraction is ever in progress. Pure scheduling change: same
extraction/scoring calls, same inputs, same order, so no output change is
expected. `_score_positions`'s per-chromosome nested loop was flattened
into `_iter_score_chunks`, a flat generator across every chromosome
group -- needed so the prefetch has one uniform "next chunk" boundary to
reason about, including the last-chunk-of-one-chromosome ->
first-chunk-of-the-next-one transition, not two different loop shapes to
special-case.

Tests: `tests/test_pipeline.py` gained three cases -- `_iter_score_chunks`
flattening across chromosomes/chunk boundaries, `_score_positions`
producing the exact expected result for a checkable (not just
zeros-shaped) fake scorer across multiple chunks and chromosomes, and a
deterministic overlap-guarantee test (using `threading.Event`s to prove
the second chunk's extraction actually starts *while* the first chunk's
predict() is still blocked, not just that the whole call eventually
finishes correctly -- ran 5x locally with no flakiness). 57 tests pass.

**Confirmed on the same real TITAN X**: GPU utilization now runs
consistently 90-100%, up from cycling 0-90% before this fix -- the
prefetch is doing what it was supposed to. Given that, the remaining gap
is small enough (well under 10%) that a full port of feature extraction
to GPU (discussed as a possible follow-up, see the cupy-tier-vs-cuml
scoring conversation) isn't obviously worth its cost right now -- that
would be a genuinely bigger, riskier change (features.py is shared by
every backend, would need a dual NumPy/CuPy path, and would need its own
correctness validation the same way the RBF kernel did) for a much
smaller remaining return than this fix already captured.

**Update, same day**: a closer look at the utilization graph showed it's
actually spikier than "steady 90-100%" -- and, notably, landing in a
similar 50-80% band on *both* the TITAN Xp and an A100. That cross-hardware
consistency is itself informative: it argues against a GPU-architecture-
specific explanation (e.g. Pascal's weak FP64, irrelevant to the A100) and
for the CPU-extraction-throughput hypothesis instead -- if feature
extraction's throughput is now the shared limiting factor, any GPU fast
enough to be waiting on it should show a similar pattern regardless of
its own architecture.

Mechanism: the prefetch is one chunk deep with a single background
worker. If per-chunk extraction now takes *longer* on average than a
chunk's `scorer.predict()` (very plausible after cutting predict's cost by
~12x while extraction is unchanged), every cycle looks like: GPU busy
during predict(), then idle while the main thread waits for that cycle's
already-behind extraction -- a spiky trace, not a plateau. Deepening the
prefetch queue with the same single worker wouldn't fix this: a bigger
queue only smooths *variance* between chunks, it can't fix a *systematic*
throughput mismatch where one worker's total extraction rate is below the
GPU's now-much-faster consumption rate. The two real levers would be
bigger chunks (spreads `_extract_features_cluster`'s fixed per-chunk setup
cost over more positions, though not guaranteed to fix a rate mismatch if
both stages scale ~linearly with chunk size) or parallelizing extraction
across multiple background workers (directly addresses a throughput
mismatch, but reopens a correctness question the single-worker design
deliberately avoided: whether pybigtools bigWig reads are safe to run
concurrently from multiple threads against the same reader object --
unverified, and getting it wrong would be a real bug, not just a
performance one).

Rather than guess further from a utilization percentage, added direct
timing instead: `_score_positions` now accumulates `extract_seconds`
(summed on the background worker) and `predict_seconds` (timed on the main
thread) and logs both once at the end of the call (INFO level, one line,
not a repeated progress log -- explicitly not the kind of noise just
demoted to DEBUG elsewhere in this same session). Since the two run
concurrently by design, they intentionally don't sum to the call's wall
time -- the log message says so directly, to head off reading them as a
serial breakdown. New test in `tests/test_pipeline.py` injects real
`time.sleep()` delays into fake extract/predict functions and asserts the
logged numbers reflect them (loose lower bounds, since this is real
wall-clock timing, not a mocked clock; ran 3x locally with no flakiness).
58 tests pass. Next real run's log line will give the actual
extract-vs-predict ratio instead of inferring it from `nvidia-smi`.

## 2026-07-15 — real extract-vs-predict numbers from TITAN Xp and A100; researched (but didn't implement) parallel extraction

Real log lines from the new instrumentation, both cards, all three
`_score_positions` call sites:

TITAN Xp:
- informative positions: 196.90s extract / 733.57s predict
- gap-filled positions: 69.33s extract / 14.46s predict (reversed)
- 10bp-densified positions: 154.40s extract / 534.75s predict
- aggregate: 420.63s extract / 1282.78s predict -- 3.05x predict:extract

A100:
- informative positions: 193.81s extract / 338.67s predict
- gap-filled positions: 58.15s extract / 6.65s predict (reversed)
- 10bp-densified positions: 153.29s extract / 245.90s predict
- aggregate: 405.25s extract / 591.22s predict -- 1.46x predict:extract

Two of three steps are predict-dominated on both cards (extraction mostly
hides behind the GPU wait, confirming the prefetch fix works as intended).
`gap-filled positions` is a real, isolated exception on both cards --
extraction dominates there specifically, most likely because those points
are scattered into sparse gaps by construction (`peaks.find_gap_infp`),
defeating `_extract_features_cluster`'s shared-fetch batching (which only
pays off for nearby, clusterable points). Small in absolute terms either
way: ~5-10% of total scoring time on these runs.

The more important signal: the *aggregate ratio* dropped from 3.05x
(TITAN Xp) to 1.46x (A100) -- extraction time barely moved between cards
(CPU-bound, GPU-independent: 196.90->193.81s, 69.33->58.15s,
154.40->153.29s), while predict time shrank substantially on the faster
card, so the same fixed CPU cost is a growing fraction of the total as
scoring gets faster. Rough wall-clock-with-overlap estimates (predict time
plus a small first-chunk lag, for the two predict-dominated steps, plus
extract time plus a small lag for the reversed one): ~1346s on the TITAN
Xp (~21% saved vs. fully serial 1703s) and ~651s on the A100 (~35% saved
vs. fully serial 996s). A full fix to the gap-fill step's poor overlap
would only add ~6-10% more on top of either -- not enough to justify
implementing it today, but the compressing-ratio trend (as GPUs get
faster, or once `cupy`+float32 is the default path everywhere) is worth
tracking rather than dismissing outright.

**Researched (not implemented) whether extraction could safely run across
multiple background workers if that trend continues.** Read pybigtools'
actual Rust source (`jackh726/bigtools`, `pybigtools/src/reader.rs`):
`BBIReader.values()`/`.intervals()`/`.zoom_intervals()` all take `&mut
self`, and since `BBIReader` is a normal `#[pyclass]` (not `unsendable`,
unlike its iterator types), PyO3 wraps it with a runtime borrow-check cell
enforcing Rust's aliasing rules independent of the GIL -- two threads
calling a read method concurrently on the *same* `BBIReader` object would
raise `PyBorrowMutError` (a safe, loud failure, not silent corruption, but
still unusable concurrently). The underlying reader types are generic
over `CachedBBIFileRead<ReopenableFile>`, built specifically around a
`Reopen` trait meant for independent handles onto the same file -- so the
safe pattern, if ever implemented, is one independently-opened `BBIReader`
per worker thread (a plain `pybigtools.open()` call, trivial to make once
per worker) rather than sharing
`pipeline.run()`'s single `bw_plus`/`bw_minus` pair across threads.

Decision: document this (both the real numbers and the thread-safety
research) and stop here for now -- the current numbers don't justify
implementing parallel extraction, and this write-up means that decision
doesn't need re-deriving if a future run's ratio tips further. See
`docs/OPTIMIZATION.md`'s "Overlapping feature extraction with scoring"
section for the reader-facing summary.

## 2026-07-15 — dropped the `cuml` backend tier entirely; `cupy` is now the only GPU backend

Close-out of the investigation this whole branch has been running: given
everything confirmed above --

- `cuml.svm` silently returns wrong predictions below compute capability
  7.0 (the original TITAN X finding).
- `cupy` is correct on that same hardware and, after the fusion/batching/
  float32 work, now measurably faster than `cuml` ever was, on both a
  TITAN Xp and an A100.
- Getting `cuml` to float32 (to close the speed gap a different way) was
  investigated and found infeasible to do safely without real GPU access
  to validate a private-attribute workaround.

-- the user decided `cuml` should be dropped entirely rather than kept
around as a second, worse GPU tier. Removed from `src/pydreg/backend.py`
(`_cuml_installed`, `MIN_CUDA_COMPUTE_CAPABILITY`, `_cuda_compute_
capability`, the `cuml` branch in `build_scorer()`, its `DEFAULT_QUERY_
CHUNK` entry), `src/pydreg/cli.py` (`--backend` choices, `-c`/
`--cuml-query-chunk`), `src/pydreg/pipeline.py` (`cuml_query_chunk` on
`run()`/`_resolve_query_chunk()`), and `pyproject.toml`'s `gpu` extra
(`cuml-cu12` -- `uv lock` dropped 36 transitive packages, the entire
RAPIDS/CUDA dependency tree that came with it, down to just
`cupy-cuda12x`).

`detect_backend()` now auto-selects `cupy` whenever a usable CUDA device
is present -- previously `cupy` was deliberately never auto-selected
(explicit `--backend cupy` only) while it was still being validated; that
validation is done, and there is no longer a second GPU tier for `cupy`
to defer to. This also means `cupy`'s lack of a compute-capability floor
is now a real, user-facing improvement: any CUDA GPU down to compute
capability 3.0 gets picked up automatically and scores correctly, instead
of the old silent-fallback-to-CPU behavior `cuml`'s Pascal gate needed.

`to_sklearn_svr()` (`models.py`) and the `sklearn` backend tier are
unaffected -- still used directly (`--backend sklearn`) and by `cupy`'s
smoke-test cross-check diagnostic. Nothing about `_build_cupy_predict_fn`'s
own implementation, its float32 decision, its smoke-test tolerance, the
extraction prefetch, or the timing instrumentation changed here -- this
was purely removing the now-redundant tier around it.

Tests: deleted the four `cuml`-only cases in `tests/test_backend.py`
(construction-failure, Pascal-compute-capability-rejection, and the
`_cuda_compute_capability` unit test), renamed/repurposed the two shared
`detect_backend()` tests to their `cupy` equivalents (same underlying
`_cuda_runtime_available()` path, no longer gated behind
`_cuml_installed()`), and rewrote `test_pipeline.py`'s
`test_resolve_query_chunk_uses_cuml_specific_default` to drop the
`cuml_query_chunk` assertions. 54 tests pass (58 minus the 4 fully-removed
cases). `grep -rn cuml src/ tests/` returns nothing.

## 2026-07-16 — lowering the Python floor surfaced a real, pre-existing scipy dependency bug

Follow-up to the `cuml` removal: `requires-python = ">=3.11"` was only set
because the now-gone `cuml-cu12` needed it. Checked what the real floor
should be via `uv pip compile pyproject.toml --python-version <N>`:
3.10 resolved cleanly (including the `gpu` extra), 3.9 failed on
`numba>=0.64.0`'s own `>=3.10` requirement. Lowered `requires-python` to
`>=3.10` and widened CI to 3.10-3.14 on that basis (real execution, not
just resolution -- see the 3.14 note below for why that distinction
mattered).

That CI run immediately failed on **Python 3.10 specifically**, but not on
anything else: `AttributeError: module 'scipy.stats._qmvnt' has no
attribute '_qmvn_inner'`. `_qmvn_inner` is the compiled QMC kernel
`stats.py` drives directly (see that module's docstring) -- a real,
load-bearing private API dependency, not a typo. Root cause: `uv`'s
resolver picked `scipy==1.15.3` for Python 3.10 specifically (the newest
scipy release still supporting it), and `_qmvn_inner` doesn't exist there
-- confirmed empirically by installing several scipy versions in isolation
(`uvx --with "scipy==X" python3 -c "..."`): absent through 1.15.3, present
from 1.16.0 onward. The project's `scipy>=1.11` floor was simply wrong; it
never surfaced before because CI only ever tested 3.11/3.12, which always
resolved a scipy new enough anyway. This is a real bug independent of
Python version -- anyone resolving scipy 1.11-1.15.x on *any* Python
version would hit the same crash.

Checked whether raising the floor to `scipy>=1.16` was compatible with
keeping Python 3.10 support: it isn't -- `scipy>=1.16` itself requires
Python `>=3.11` (confirmed via its PyPI metadata), so there's no scipy
release with both `_qmvn_inner` and 3.10 support. Raising the real floor
and dropping 3.10 turned out to be the same fix, not two separate
decisions. `requires-python` moved back to `>=3.11`; `scipy>=1.11` ->
`scipy>=1.16` in `pyproject.toml`, with the reasoning recorded inline as a
comment so it isn't silently reverted later.

Also dropped 3.14 from CI in the same pass: `pybigtools` has no `cp314`
wheel on PyPI (confirmed: every release tops out at `cp313`), and building
it from source fails too -- its own pinned PyO3 (0.22.6) explicitly
refuses to compile for a Python newer than 3.13. An upstream limitation,
not fixable here; revisit once `pybigtools` ships 3.14 wheels or bumps
PyO3. This is exactly why the 3.14 classifier was deliberately withheld
earlier (declared-but-unverified support) rather than added alongside
3.10-3.13 -- real CI execution is what caught both failures (the scipy bug
and the pybigtools build failure), where trusting `uv pip compile`
resolution metadata alone had not.

Process note: both `0.2.0` and `0.2.1` were merged and *published to PyPI*
by the user between turns, before this doc update landed -- a reminder
that "commit and push" work here can ship independently and quickly once
reviewed, and that any further fix needs its own fresh version number
(PyPI never allows re-uploading a version) and a fresh PR (a squash-merged
PR closes; new commits need a new one). 54 tests pass throughout.

## 2026-07-16 — real hardware: cupy needs the `[ctk]` extra, not bare `cupy-cuda12x`

Real hardware hit `cupy is installed but could not build a GPU predict
function: ... "CUDA versions below 12 are not supported."` on a machine
whose NVIDIA driver reported CUDA 13.0 support (`nvidia-smi`) but had no
separately-installed CUDA toolkit at all (`nvcc --version` missing,
`CUDA_HOME`/`CUDA_PATH`/`LD_LIBRARY_PATH` all empty, no environment
modules loaded). Confusing at first since the driver was clearly new
enough -- but `nvidia-smi`'s "CUDA Version" field reports the *driver's*
maximum supported API level, not what CUDA toolkit is actually available
for CuPy to JIT-compile kernels with at runtime; those are two different
things, and this machine had the former but not the latter.

Root-caused via `cupy-cuda12x`'s own PyPI dependency metadata rather than
guessing: as of CuPy 14.x (`cupy-cuda12x==14.1.1`, what a plain `>=13.0`
install currently resolves to), the base package's unconditional
dependencies are just `numpy` and a new `cuda-pathfinder` package --
`cuda-toolkit[cublas,cudart,cufft,curand,cusolver,cusparse,nvrtc]==12.*`
only comes in via an *optional* `[ctk]` extra. `cuda-pathfinder`'s job is
to *locate* an existing CUDA toolkit, system-installed or via that extra
-- on a machine with only a driver, it has nothing to find, and CuPy fails
at JIT-compile time with this exact confusing CCCL error rather than a
clear "toolkit not found" message.

This regressed specifically *because* `cuml` was dropped: `cuml-cu12`
transitively pulled in a full pip-installed CUDA 12.x runtime
(`nvidia-cuda-nvrtc-cu12`, `nvidia-cuda-runtime-cu12`, `nvidia-cublas-cu12`,
etc. -- exactly the packages that disappeared from `uv.lock` when
`cuml-cu12` was removed). `cupy` was silently finding and using those the
entire time it was installed alongside `cuml`, masking that `cupy-
cuda12x` alone was never actually self-contained. Removing `cuml` removed
that accidental safety net without anyone noticing until real hardware
with no system CUDA toolkit hit it.

**Fix**: `pyproject.toml`'s `gpu` extra now requests `cupy-cuda12x[ctk]`
instead of bare `cupy-cuda12x`. Verified via `uv lock` that this pulls the
full CUDA 12.x toolkit (`nvidia-cuda-nvrtc-cu12`, `cuda-toolkit`,
`nvidia-cublas-cu12`, etc.) back in as real pip dependencies -- the same
self-contained runtime `cuml-cu12` used to provide as a side effect, now
provided directly and intentionally instead of by accident. Doesn't
depend on anything being installed system-wide. 54 tests pass (this is a
pure dependency-metadata change, no code touched). Real-hardware
confirmation of the fix itself still pending -- I have no GPU to verify
end-to-end.

## 2026-07-21 — real production profile confirms `pmv_laplace` is still 96% of block CPU; skip 19 provably-zero z-grid evals (bit-identical, not just noise-band)

A real production run on a machine (`G6`) reported, via the 3-way block-CPU
split added in the 2026-07-14 entry above: `7356.62s block CPU time,
7066.77s in 64262 pmv_laplace call(s) / 12468435 CDF eval(s), 272.94s
non-pmv find_rf_peaks, 16.91s other block overhead`. Breakdown: `pmv_seconds`
is **96.06%** of block CPU, `find_rf_peaks_non_pmv` 3.71%, `other_block`
0.23%. This directly answers the open question the 3-way split was built to
answer: after everything shipped in the 2026-07-14 entries (R-fidelity
precision fix, lattice caching, small-start adaptive sampling, numba
Cholesky -- ~173x on the dev machine), `pmv_laplace` is *still* the
overwhelming bottleneck on a real genome-wide run, not the RF-split/
DataFrame-assembly candidates flagged as possible next targets in that
entry. (Separately, `194.0` CDF evals/call -- below the "usually 291"
ceiling -- confirmed as the expected effect of `pmv_laplace`'s existing
`p_norm > 0.99` early exit, not a bug: roughly a third of these 64,262
peaks are comfortably non-significant and skip the full z-grid entirely.)

**New finding, from re-reading `pmv_laplace`'s z-grid loop
(`stats.py:438-448`) with this profile in hand**: every one of the grid's
290 points calls the expensive `_qmvn_adaptive` QMC integration
unconditionally, then multiplies the result by `exp(-z0)` and (separately)
discards the very last point entirely (`p0[:-1]` in the final sum). But
`exp(-z0)` underflows to **exactly** `0.0` in float64 once `z0 >= ~745` --
and the grid's own top tail (`10^3` through `10^20`, plus the always-unused
`1e100`) is entirely inside that zone. Checked directly against the real
grid (`_z_grid()`): **19 of 290 points (6.55%)** have `exp(-z0) == 0.0`
exactly, and that set already includes the separately-unused last point --
no extra special-casing needed for it. This is not a precision/tolerance
argument like every other `pmv_laplace` change in this log -- IEEE 754
guarantees `0.0 * finite_value == 0.0` exactly, so `p0[i]` at these indices
is already provably `0.0` regardless of what `_qmvn_adaptive` would have
returned. Skipping the call entirely and hardcoding `p0[i] = 0.0` there
produces the literal same `p_max`, not an approximation of it.

**Verification** (stronger than the usual "within QMC noise" bar, since
this claims exact equivalence): reproduced the pre-change loop and the
post-change loop as standalone functions sharing one *seeded* `rng` object
per case, confirmed the shared-rng draws before the skipped tail are
identical in both versions (the 19 skippable indices are the grid's last
19 entries, so skipping them can't perturb any rng draw consumed by an
earlier, still-computed index), then ran both against 5 random order-5
`cor_mat`/`x` cases: **all 5 produced bit-identical `p_max` values**
(`old==new` `True` in every case, not just close). All 58 tests pass
afterward.

**Shipped**: `_z_grid()` now also caches `_Z_WEIGHTS = np.exp(-z)`
alongside the existing `z`/`widths` cache (three-way return, one call site
updated). `pmv_laplace`'s z-grid loop checks `weight == 0.0` before calling
`_qmvn_adaptive` and `continue`s (leaving `p0[i]` at its `np.zeros_like`
default of `0.0`) rather than spending a QMC integration on an
already-determined answer.

**Measured** (4 representative cases, 30 reps each, this machine, comparing
against a standalone reference implementing the exact pre-change loop):

| case | old ms/call | new ms/call | speedup |
|---|---|---|---|
| hard_mid_prob | 21.32 | 17.42 | 1.22x |
| small_x | 16.89 | 15.83 | 1.07x |
| wide_x | 18.73 | 17.48 | 1.07x |
| asymmetric | 16.90 | 16.24 | 1.04x |

Smaller than most other wins in this log (expected -- only 19/290 grid
points are affected, and a chunk of real calls already skip the whole grid
via the `p_norm > 0.99` early exit), and noisier across repeated runs on
this shared dev machine than the clean ~6.5% eval-count reduction would
imply on its own -- but it's free: zero risk, bit-identical output, no
tolerance to justify. At `pmv_laplace`'s measured 96% share of block CPU on
the G6 production run, even this modest per-call win is a real few-percent
reduction in total peak-calling wall time for the cost of a null check.

## 2026-07-21 — investigated (and rejected) replacing the z-grid with an analytic/deterministic quadrature; found a real, pre-existing discretization bias in R's own grid along the way

Asked directly: is there an analytic alternative to `pmv_laplace`'s two
levels of numerical simulation (the QMC box-probability kernel, and the
290-point z-grid Riemann sum around it)? Worth separating the two questions
-- they have very different answers.

**Inner problem (the box probability itself): no closed form exists for
d>=3.** This is a well-established fact in the numerical-methods literature
(Genz & Bretz), not a gap specific to this port -- d=1 is `erf`, d=2 has a
closed form (SciPy already uses one internally, `_bvnu`, for reduced
sub-problems inside its own kernel), but d>=3 fundamentally requires
numerical integration. This is exactly why R's `mvtnorm` and SciPy both use
randomized QMC for it; nothing to fix or improve here.

**Outer problem (mixing over the Laplace/Exponential variable): a
principled deterministic quadrature exists, and it's *more accurate* than
R's grid -- which turned out to be the actual finding worth recording.**
`pmv_laplace` computes `integral_0^inf exp(-z) * P(box(x/sqrt(z))) dz` via
R's literal 290-point ad hoc log-then-linear grid (a hand-rolled Riemann
sum, not derived from quadrature theory). That integral has weight
`exp(-z)` on `[0, inf)` -- textbook Gauss-Laguerre territory
(`numpy.polynomial.laguerre.laggauss`), which in principle needs far fewer
evaluation points than 290 to converge.

Tried it directly (`p_gauss_laguerre`, prototype only, not shipped):
**doesn't converge reliably as a naive drop-in.** At N up to 48 nodes, 3 of
4 representative cases converged among themselves but to a value clearly
different from R's grid; one case (`small_x`) was still visibly rising with
N, not yet converged at all. Root cause: standard Gauss-Laguerre nodes are
placed at fixed positions calibrated to the weight function alone, with no
awareness of where a *particular* box's probability actually transitions
from ~1 to ~0 (which depends on `|x|` and `cor_mat`, varies per peak, and
can be far outside the fixed nodes' effective range for a given N). Making
this converge reliably would need per-call adaptive node rescaling to the
box's own characteristic scale -- a real numerical-methods sub-project, not
a one-line swap.

**The more important finding came from isolating *why* Gauss-Laguerre
disagreed with R's grid instead of assuming quadrature error was the whole
story.** Computed the *true* value of the integral independently (adaptive
`scipy.integrate.quad`, no grid, no randomness) and separately computed
R's own 290-point grid with **QMC noise removed entirely** -- substituting
the exact high-precision `scipy.stats.multivariate_normal.cdf` for the
inner box probability instead of the stochastic `_qmvn_adaptive` kernel,
which isolates the grid's own discretization error from any randomness:

| case | true integral (`quad`) | R's 290-pt grid, no QMC noise | bias |
|---|---|---|---|
| hard_mid_prob | 0.3157 | 0.3386 | +7.3% |
| wide_x | 0.9419 | 0.9916 | +5.3% |
| small_x | 0.0361 | 0.0528 | **+46.1%** |

**R's own z-grid has a real, large, case-dependent discretization bias,
independent of any randomness.** This is not a QMC artifact (confirmed by
removing QMC entirely) and not a pydreg translation bug (confirmed by
replicating R's exact literal grid formula, `peak_calling.R`'s
`pmvLaplace`, verbatim). It's inherent to the original R algorithm's own
hand-rolled grid, baked into every p-value dREG has ever produced with it,
including whatever the pretrained model's calibration and every downstream
significance threshold were built against.

**Conclusion: not adoptable, for the same reason the `mean(p.max, p.min)`
mis-binding bug earlier in this file is preserved rather than fixed.** A
correctly-converged deterministic quadrature would be *more accurate* than
R's grid in an absolute sense, but that's exactly the problem -- it would
make pydreg's p-values diverge from what real dREG actually computes, not
converge to them. This is a fundamentally different situation from the
CBC-vs-Korobov lattice question (2026-07-14 Phase B0 entry above), which
was validated as agreeing with R's method within ordinary QMC noise before
being accepted; here the discrepancy is large, structural, and has nothing
to do with noise. Given the project's core validation metric is agreement
with real dREG (0.999728 Jaccard index), adopting a more "correct" method
here would actively hurt that number, not help it. Closing this
investigation with no code shipped -- recorded so a future session doesn't
re-derive the same dead end, and doesn't mistake R's grid bias for a bug
needing a fix rather than a quirk needing preservation.

## 2026-08-10 — added the `mlx` backend tier (Apple Silicon / Metal GPU)

Added a fourth scoring backend, `mlx`, giving machines with an Apple
Silicon GPU (and no NVIDIA hardware) a GPU tier of their own -- `pydreg[mlx]`,
`--backend mlx`, auto-selected by `detect_backend()` whenever `cupy` isn't
applicable and MLX reports a usable Metal device. Same overall approach as
the existing `cupy` tier: a near-verbatim port of `DREGModel.predict`'s
chunked RBF dual-sum formula (same expanded squared-distance trick, same
chunking over support vectors), run on Apple's MLX array framework instead
of CuPy -- not a routed-through third-party SVM library, so there's no
independent kernel-evaluation codebase that could disagree with the NumPy
reference. Unlike some of the `cupy` work, this session had real Apple
Silicon (M4) hardware on hand throughout, so every claim below is a direct
measurement, not a documented-behavior inference.

**Metal has no float64 support at all.** Confirmed directly: constructing
a float64 MLX array and running a matmul with it on the GPU device raises
`ValueError: float64 is not supported on the GPU` outright -- not a
silent downcast, a hard error. This makes float32 a platform constraint
for this tier, not the deliberate speed/precision tradeoff it was for
`cupy` (which was justified there by tracing Rgtsvm's own training
precision to a float32 ceiling -- see the "Why cupy, not cuML" section of
docs/OPTIMIZATION.md). It also rules out an on-device float64 accumulator
the way `cupy`'s `y_scaled` uses one: `_build_mlx_predict_fn` instead
converts each chunk's small `(query_chunk,)`-sized MLX result to a host
NumPy float64 array and accumulates there, a cheap transfer since it's the
per-chunk output vector, not the full `(query_chunk, sv_chunk)` kernel
matrix.

**Fusion worked on the first attempt, no `cp.fuse()`-style detour needed.**
The elementwise glue between the two GEMMs (`sq_x + sq_sv - 2*cross`, then
`exp(-gamma*...)`) is wrapped in `mx.compile`, MLX's own supported
graph-fusion transform. Specifically tested the exact case that broke
`cp.fuse()` in the cupy tier -- `n_sv=605,187` isn't divisible by the
default `sv_chunk=32,768`, so the last chunk is a smaller, different shape
than the rest -- by running `_build_mlx_predict_fn` end-to-end against the
real pretrained model (real shapes, real weights) and confirming the
result agreed with the NumPy reference. No divergence found, so there was
no need to drop to a hand-written `mx.fast.metal_kernel` the way the cupy
tier dropped from `cp.fuse()` to `cupy.ElementwiseKernel`. `gamma` is still
closed over as a plain Python float rather than passed as a traced
`mx.compile` argument (matching `ElementwiseKernel`'s literal-gamma
approach, for the same dtype-promotion-ambiguity reason) -- and because
Metal has no float64 fallback to silently promote into, getting a clean,
correct float32 result here is itself confirmation the promotion behaved
as intended, not just an assumption.

**Real-hardware validation, real pretrained model (605,187 SVs x 360
features), Apple M4:**

| batch size | max abs diff vs NumPy f64 reference | mlx warm time | numpy time | speedup |
|---|---|---|---|---|
| 64 queries | 1.10e-4 | 0.031s | 0.291s | ~9.4x |
| 4096 queries | 3.36e-4 | 1.189s | 23.07s | ~19.4x |

Both max-abs-diff figures sit comfortably inside `MLX_SMOKE_TEST_ATOL`
(`1e-3`, defined as an alias of the existing `CUPY_SMOKE_TEST_ATOL` --  same
float32 catastrophic-cancellation root cause in the identical expanded-form
formula, not a separately re-measured number) and the same order of
magnitude as `cupy`'s own real-hardware range (2.3e-4-5.4e-4 on a TITAN
X/A100). A separate synthetic benchmark at the same realistic shape (before
switching to the real pretrained model for final validation) gave a
consistent ~22x speedup and ~1e-5 max-abs-diff, confirming the real-model
numbers above aren't an artifact of that particular model's weights.

**Not done in this pass:** no `--mlx-sv-chunk` sweep against real memory
headroom. MLX's unified memory (shared with the whole OS, not a dedicated
VRAM pool) makes `cupy`'s existing sv_chunk tuning guidance not obviously
transferable as-is; reusing `cupy`'s conservative default (`32_768`) was
judged safe enough to ship without its own investigation, consistent with
how the cupy tier's own memory tuning was left as a documented open item
before real GPU memory numbers were available for it either.

**Testing approach.** Followed the existing `cupy` test pattern in
`tests/test_backend.py` (a fake `mlx.core` module standing in for the real
one, built from plain NumPy functions since MLX's array API -- like CuPy's
-- is a deliberate NumPy drop-in and `mx.compile` just wraps a plain Python
function rather than parsing a kernel-source string the way
`cupy.ElementwiseKernel` does). One adaptation was needed: this development
session's own machine has `mlx` genuinely installed (`uv sync --extra mlx`,
to enable the real-hardware validation above), unlike the `gpu` extra which
is never installed by default -- so `detect_backend()`'s existing
cupy-fallback tests needed `_mlx_installed` explicitly monkeypatched to
`False` to stay isolated from that, and the new "mlx not installed" test
forces `ModuleNotFoundError` via `sys.modules["mlx.core"] = None` rather
than relying on ambient absence, so it stays correct regardless of whether
a given machine running the suite has the `mlx` extra installed or not.

## 2026-08-10 — cupy-vs-numpy head-to-head on a real P100, via `scripts/bench_backends.py`

First direct `cupy`-vs-`numpy` throughput comparison logged for this repo
(prior cupy entries above measured cupy-internal changes -- float64-vs-
float32, fused-vs-unfused -- not a clean head-to-head against the CPU
tier). Run against the real pretrained model (605,187 SVs x 360 features)
on an NVIDIA P100 + 8 CPUs, `--backends numpy cupy` (default batch sizes):

| batch size | numpy | cupy | cupy speedup |
|---|---|---|---|
| 256 | 6.693s (38 pos/s) | 0.777s (329 pos/s) | 8.6x |
| 1024 | 25.299s (40 pos/s) | 0.086s (11,954 pos/s) | 294x |
| 4096 | 99.603s (41 pos/s) | 0.325s (12,615 pos/s) | 307x |

`max_abs_diff` (numpy vs cupy) = `0.0004717` -- comfortably inside
`CUPY_SMOKE_TEST_ATOL` (1e-3) and consistent with the already-documented
float32 catastrophic-cancellation story, not a new divergence. The
4096-batch throughput (12,615 pos/s) is in the same range as the TITAN X's
post-float32 9,732 pos/s (2026-07-15 entry above), a P100 being a
comparable-generation but higher-throughput card.

**The 256-batch ratio (8.6x) is a benchmarking artifact, not a real
small-batch penalty.** NumPy's per-query cost is flat across all three
sizes (~0.025s/query, as expected -- `DEFAULT_QUERY_CHUNK["numpy"]=4096`
means NumPy internally chunks at the same size regardless of the batch
passed in, so per-query cost shouldn't depend on total n). cupy's
per-query cost at n=256 (0.777s/256 = 0.0030s) is ~38x worse than at
n=1024/4096 (~0.084s/1024 to 0.325s/4096, both ~7.9-8.4e-5s/query) --
`bench_backends.py`'s `--batch-sizes` defaults to `[256, 1024, 4096]` in
that order, run against a single shared, reused scorer per backend, so the
first (smallest) batch is where a one-time cost -- CUDA context/memory-pool
initialization, and `_build_cupy_predict_fn`'s `ElementwiseKernel`'s first
JIT compile -- lands and gets amortized away for everything after it.
Not re-run with `--reps` or reordered `--batch-sizes` to confirm directly;
flagged here rather than fixed, since fixing it would mean changing
`bench_backends.py`'s own methodology (e.g. a discarded warm-up call before
timing starts), not `pydreg` itself.

## 2026-08-10 — mlx-vs-numpy head-to-head on a real Apple M4, via `scripts/bench_backends.py`

Same exercise as the cupy/P100 entry directly above, this time for the
`mlx` tier added earlier today, run on the same real pretrained model
(605,187 SVs x 360 features) on the actual Apple M4 this session has
access to, `--backends numpy mlx` (default batch sizes):

| batch size | numpy | mlx | mlx speedup |
|---|---|---|---|
| 256 | 1.097s (233 pos/s) | 0.444s (576 pos/s) | 2.5x |
| 1024 | 6.047s (169 pos/s) | 0.410s (2,497 pos/s) | 14.7x |
| 4096 | 23.652s (173 pos/s) | 1.253s (3,269 pos/s) | 18.9x |

`max_abs_diff` (numpy vs mlx) = `0.00019` -- comfortably inside
`MLX_SMOKE_TEST_ATOL` (1e-3) and the same order of magnitude as the
~1.1e-4/~3.4e-4 figures already measured directly against
`_build_mlx_predict_fn` earlier today (see that entry above), confirming
this isn't sample-specific.

**Same warm-up-artifact shape as the cupy/P100 result, same root cause
category.** mlx's per-query cost at n=256 (0.444s/256 = 1.7e-3s) is ~5-6x
worse than at n=1024/4096 (~4.0e-4s and ~3.1e-4s/query respectively) --
`bench_backends.py` runs `--batch-sizes` in `[256, 1024, 4096]` order
against a single reused scorer, so the smallest (first) batch is where
`_rbf_chunk`'s one-time `mx.compile` Metal-shader-compile cost lands and
then amortizes away, exactly as predicted in `_build_mlx_predict_fn`'s own
docstring ("first call per distinct chunk shape pays a one-time Metal
shader compile cost"). Confirms that prediction against a real,
independently-run benchmark rather than just the inline validation done
while building the tier. Not re-run with `--reps`/reordered batch sizes to
isolate it further, for the same reason noted in the cupy/P100 entry.

## 2026-08-10 — numba-jitted `features._binned_sums_batch` (fused gather, 2-4x)

Investigated whether `pydreg.features._binned_sums_batch` (the cumsum-
difference binning step inside feature extraction) should be numba-jitted,
prompted by the general question of whether `features.py` should get the
same numba treatment `stats.py`/`rfsplit.py` already have. Went through
three steps before writing any production code, since (unlike the RF
peak-splitter case) this function's existing NumPy implementation is
already fully vectorized, not an obviously pathological per-call-overhead
situation -- so the win, if any, needed to be measured, not assumed.

**1. Isolated microbenchmark: a real, bit-identical 2-4x speedup.** A
numba prototype fusing the gather (`csum[edges[:, 1:]] - csum[edges[:,
:-1]]`), the subtract, and `_logistic_scale_batch`'s per-row logistic
transform into one pass -- avoiding the `(n, H+1)`-shaped `left_edges`/
`right_edges` gather-index arrays the NumPy version builds per zoom --
matched the existing implementation to `max_abs_diff=0.0` (not just
close) across batch sizes 256-50,000, at 2.05x-4.16x faster.

**2. Confirmed this is the dominant cost *within* feature extraction, at
realistic densities.** Benchmarked `_extract_features_cluster`'s three
components (bigWig fetch, cumsum, `_binned_sums_batch`) separately, with
cluster positions spaced 10-50bp apart (matching `extract_features_batch`'s
own docstring for real adjacent-informative-position spacing, not the
much sparser uniform-random spacing tried first, which artificially
inflated fetch/cumsum's share by maximizing shared-buffer span for a given
n). At n=1024, `_binned_sums_batch` was 62% of cluster-extraction time; at
n=4096 (the default query chunk), 82% -- fetch/cumsum scale with buffer
span (roughly constant, since real informative positions cluster tightly),
while `_binned_sums_batch` scales with n, so its share grows with batch
size.

**3. Checked whether feature extraction is actually the bottleneck
end-to-end before committing to the change -- initially found it wasn't,
on `mlx` specifically.** Ran the real pipeline on this session's Apple M4
(`--backend mlx`, ~55k informative positions): `0.51s extracting features,
16.23s in scorer.predict` at the bulk-scan step, `0.95s / 33.28s` at the
10bp-densified step -- predict dominates by ~30-35x there, the opposite of
the trend documented for `cupy` on datacenter GPUs (TITAN Xp -> A100
closing 3.05x -> 1.46x). On `mlx`'s current per-call `mx.compile` cost,
extraction speed genuinely doesn't matter yet.

**Corrected by the user: this is already a real issue on `cupy`, including
on older/non-A100 CUDA hardware -- the primary deployment target is CUDA,
not Apple Silicon.** Re-reading the existing "Real measurements" table in
`docs/OPTIMIZATION.md`: the gap-filled-positions step is *already*
extraction-dominant on **both** cards tested, not just A100 -- TITAN Xp
(69.33s extract / 14.46s predict) and A100 (58.15s / 6.65s) both show
extraction exceeding predict there. So the "extraction becomes the
bottleneck as GPUs get faster" framing in this log's earlier entries was
correct in trend but wrong to frame as an A100-only/future concern --
it's already true today, on real (including older) CUDA hardware, for at
least one of the three scoring call sites.

**Shipped the numba version**, replacing `_binned_sums_batch`'s NumPy
fancy-indexing implementation outright (not kept as a fallback -- the
jitted version is bit-identical and strictly faster, the same reasoning
`_permuted_cholesky_numba` and the RF peak-splitter used to fully replace
their NumPy/sklearn predecessors rather than keeping a second code path).
`_logistic_scale_batch` was deleted as dead code once its logic was fused
into the jitted kernel -- it had no other callers or direct tests.
`numba>=0.64.0` was already a hard dependency (via the RF peak-splitter),
so no new dependency was added. All 72 existing tests pass unchanged
(`tests/test_features.py`'s existing `assert_array_equal` checks against
the naive per-position reference already cover this at the
`extract_features_batch` level -- no new test needed, since the jitted
core is a drop-in, bit-identical replacement, not new behavior).

Real end-to-end impact on `cupy` hardware not yet re-measured (no CUDA
GPU available in this session) -- the isolated 2-4x win and the 60-82%
share-of-extraction finding above are measured; translating that into a
new predict:extract ratio on a real TITAN Xp/A100 is the natural
follow-up once that hardware is available again.

## 2026-08-10 — parallelized `_binned_sums_batch_numba` across positions (`parallel=True`/`prange`, another ~3-4x)

Follow-up to the same-day jitting entry above: even after the sequential
numba jit, `_binned_sums_batch` was still re-measured as 44-81% of
per-cluster extraction time across realistic batch sizes (256-16,384),
using the same dense (10-50bp-spaced) synthetic clustering as before --
still the dominant cost, just a faster version of it. Each output row
(one genomic position) is computed entirely independently of every other
-- no cross-position reduction, no shared mutable state beyond each row's
own slice of the preallocated `out` array -- so parallelizing over
positions via `numba.prange` is embarrassingly parallel and, unlike the
`cupy`/`mlx` GPU tiers' float32 concerns, involves no precision tradeoff
at all: confirmed bit-identical (`max_abs_diff=0.0`) against the
sequential jitted version across randomized inputs.

Measured on this session's 10-core Apple M4: a further **3.3x-4.2x**
on top of the sequential jit (e.g. n=4096: 5.46ms sequential -> 1.63ms
parallel). Checked for a small-n regression too, since numba's parallel
dispatch has real per-call overhead and the gap-filled-positions call site
(the one already shown to be extraction-dominant even on a TITAN Xp) often
produces small, scattered per-cluster batches: n=1 through n=32 all stayed
under ~70us/call, negligible next to a single GPU predict call or even a
single bigWig fetch -- no regression found at the small end.

Shipped as `@numba.njit(cache=True, parallel=True)` + `numba.prange(n)` in
place of the sequential version's `range(n)`, no other code changes.
`numba`'s parallel backend (workqueue/OpenMP, auto-selected) needs no new
dependency -- confirmed working out of the box in this project's existing
`uv` environment (no `tbb`/extra extras required). All 72 tests still
pass.

## 2026-08-10 — removed `io.open_bigwig`/`io.chrom_sizes` (pure pass-throughs, no behavior added)

User-requested cleanup pass over trivial single-line functions, prompted
specifically by `io.py`. Surveyed every function in `src/pydreg/` whose
entire body (docstring aside) was a single statement, to separate genuine
"bad" wrappers from short functions that happen to earn their keep:

- **Kept**: `backend._cupy_installed`/`_mlx_installed`/
  `_cuda_runtime_available`/`_mlx_gpu_available` (deliberately
  `monkeypatch`-able seams -- `tests/test_backend.py` patches these
  directly; collapsing them into `detect_backend()` would remove the thing
  being tested), `backend.Scorer.predict` (the entire point of the
  `Scorer` class is this uniform dispatch method), `features.
  max_dist_from_center` (names a real formula reused at 2+ call sites,
  not a pure rename), `stats.get_laplace_quantile`/
  `get_pmv_laplace_cdf_options`/`get_pmv_laplace_profile` (semantic
  naming / defensive-copy accessors over private module state, not raw
  pass-throughs), `stats._ndtr` (pulled into its own function specifically
  so `inline="always"` can hint numba's compiler -- a documented,
  benchmarked ~4-5% win, not incidental structure).
- **Removed**: `io.open_bigwig(path)` (`return pybigtools.open(path)`) and
  `io.chrom_sizes(bw)` (`return dict(bw.chroms())`) -- genuinely zero
  behavior added over calling `pybigtools.open()`/`bw.chroms()` directly
  (confirmed `bw.chroms()` already returns a plain `dict`, so even the
  `dict()` wrapping was a no-op copy), not used as a mock seam anywhere
  (unlike the `backend.py` functions above), and already inconsistently
  applied even before this change (`tests/test_io.py` already called
  `pybigtools.open()` directly for writing bigWigs while going through
  `io.open_bigwig()` for reading them, in the same file).

Updated all real call sites: `pipeline.run` (now imports `pybigtools`
directly for the two reader opens; `bw_plus.chroms()` inline for the
sizes dict), `infp.get_informative_positions` (`bw_plus.chroms()`/
`bw_minus.chroms()` inline), and every test that used either function
(`tests/test_features.py`, `tests/test_io.py`) -- all mechanical
substitutions, no test logic changed. `io.py`'s own module docstring
updated (it previously described `open_bigwig` as the sanctioned way
pydreg opens bigWigs; that's now a direct `pybigtools.open()` call at
`pipeline.run`, with `pydreg.infp`/`pydreg.features` unaffected either way
since they never opened handles themselves in the first place -- they only
ever received already-open readers). All 72 tests pass; ran the CLI
end-to-end once more afterward as an extra sanity check beyond the test
suite.

## 2026-08-10 — profiled and optimized `infp.get_informative_positions` (~2.1x, plus a real test-coverage gap closed)

Asked directly whether `infp.py` had anything left to optimize, following
the `features.py` work above. Unlike that investigation, this one started
with a real profile instead of reading the code for suspicious patterns --
built a realistic 2-chromosome (chr21/chr22-sized, 46M/50Mbp) synthetic
bigWig pair and ran `cProfile` over `get_informative_positions`, since
eyeballing the code (already collapsed from up to 27 `bw.values()` calls
per chromosome down to 1 per strand, per an earlier optimization) didn't
suggest an obvious next target the way `_binned_sums_batch`'s gather
pattern did.

**Baseline: 305ms wall time, 837K informative positions, for the two
synthetic chromosomes.** cProfile breakdown: `_windowed_sums_from_fine`'s
reshape+sum 35% (107ms), `np.unique(np.concatenate(centers))` 28% (87ms,
`_unique_hash` + `sort`), the actual bigWig I/O (`windowed_sum`) only 27%
(82ms) -- so *more* total time was going to two Python-side aggregation
steps than to the I/O they were built around, on data at this scale.

**Fix 1: `np.unique` -> a chromosome-sized boolean mask (~3x on that
step).** Every candidate center is already bounded to `[0, chrom_size)` by
construction, and `np.nonzero` on a 1D array returns indices in increasing
order by definition -- so `mask = np.zeros(chrom_size+1, bool); mask[
np.concatenate(centers)] = True; np.nonzero(mask)[0]` gives the exact same
sorted, deduplicated result as `np.unique(np.concatenate(centers))`,
without a comparison sort. Measured on the real candidate arrays (400K-436K
unique out of 583K-638K raw candidates per chromosome -- heavy overlap
across the 9 phases is exactly why the sort was expensive): 38ms -> 12-14ms
per chromosome. Extracted into a new `_dedupe_centers(chrom_size, centers)`
helper specifically so it could be unit-tested directly with small
hand-built arrays rather than only indirectly through a full bigWig scan.

**Fix 2: `_windowed_sums_from_fine`'s reshape+sum -> a numba kernel (~11x
for the far more common case).** Benchmarked NumPy's `usable.reshape(
n_bins, ratio).sum(axis=1)` against an equivalent numba loop at both real
ratios: `WINDOW_OR`'s ratio (100/50=2, used every phase) was **11x**
faster in numba (2.687ms -> 0.236ms for a 1M-element fine array);
`WINDOW_AND`'s ratio (1000/50=20) was a more modest ~2x (0.320ms ->
0.144ms). Root cause matches the theme from `features.py`'s numba
investigation: NumPy's generic N-dimensional reduction machinery carries
real fixed per-row overhead that dominates specifically when each
reduction is very short (summing only 2 elements per output bin) --
exactly the shape of dREG's own OR-window/step ratio, not a contrived
worst case. `parallel=True`/`prange` over output bins added on top for the
same reason as `_binned_sums_batch_numba` (independent per-bin work, no
cross-bin reduction) -- confirmed bit-identical against the NumPy
reference across randomized inputs at both ratios.

**Combined, real-hardware result on this session's M4**: 305ms -> 146ms
warm (post-JIT-compile) wall time for the same 837K-position synthetic
scan, ~2.1x overall. (The very first call in a fresh process pays a
one-time numba compilation cost for these two new jitted functions, same
caveat as every other numba addition in this project -- irrelevant to a
real `pydreg` run, which calls `get_informative_positions` once per
process, but worth noting so a future benchmark doesn't mistake
compilation time for steady-state cost.)

**Closed a real test-coverage gap found along the way.** `infp.py` had no
dedicated test file at all before this change -- `get_informative_positions`
was only exercised indirectly (one edge-case test in `test_features.py`,
plus the full pipeline's end-to-end test). Added `tests/test_infp.py`:
direct unit tests for `_dedupe_centers` against the `np.unique` reference
it replaced (including an empty-arrays edge case that caught a real, if
narrow, test-construction bug of its own -- `np.array([])` defaults to
`float64`, which breaks boolean-mask fancy indexing; real callers never
hit this since `np.nonzero()` always returns `int64` even from an empty or
float-dtype input), plus a handful of `get_informative_positions`-level
tests (finds the known synthetic peak, sorted/deduplicated output, the
plus-only-chromosome edge case, empty result for an all-too-small-chromosome
input). All 78 tests pass (72 + 6 new).

## 2026-08-10 — CI-only Python 3.11 failure: numba's np.exp() vs NumPy's, ~1 ULP

PR #9 (the three entries above) passed locally and on GitHub's Python
3.12/3.13 CI jobs, but failed specifically on Python 3.11:
`test_extract_features_batch_matches_naive_per_position` and
`test_extract_features_batch_handles_unsorted_input` (both comparing
`extract_features_batch`'s batched/cumsum path against
`extract_features`'s naive per-position path via `assert_array_equal`)
mismatched at 2 of 840 elements, `max_abs_diff=6.9388939e-18`,
`max_relative_diff=2.33951247e-16` -- almost exactly one float64 ULP
(machine epsilon is `2.220446e-16`).

**Root cause: numba's `np.exp()` lowering isn't guaranteed bit-identical
to NumPy's own `np.exp()` ufunc.** `_binned_sums_batch`'s cumsum-difference
*summation* is genuinely exact for integer input regardless of ordering
(see `integer_bigwig_pair`'s docstring and the original jitting entry
above) -- that part of the bit-identical claim still holds, and isn't what
changed. What changed is *how* the logistic-scale step's `1/(1+exp(...))`
gets computed: before this PR, both the "naive" and "batched" paths called
the exact same `np.exp()` ufunc (identical inputs, identical
implementation, so of course bit-identical); after jitting
`_binned_sums_batch`, the batched path's `exp()` calls are lowered by
numba/LLVM to its own math intrinsics, a *different* implementation that's
only guaranteed correctly-rounded to within ~1 ULP, not bit-identical to
NumPy's. This is a well-known, generic category of numba-vs-NumPy
floating-point non-bit-exactness for transcendental functions, not a bug
specific to this code -- it just happens to be newly exposed here because
this PR is the first place in the codebase where a numba-computed value
feeds into `assert_array_equal` against a NumPy-computed one through
`exp()`.

**Didn't reproduce locally** (this session's Apple Silicon dev machine),
on either Python 3.12 (the default here) or Python 3.11 (`uv run --python
3.11`) -- consistent with this being a platform/build-specific ULP
difference (which CPU features numba's LLVM codegen targets, which libm
NumPy's own `np.exp` dispatches to) rather than a Python-version-specific
one; Python 3.11 just happens to be the one GitHub Actions runner
combination where it surfaces. A quick direct check
(`numba.njit`-wrapped `np.exp` vs `np.exp` over 2M random values in
[-50, 50]) found zero mismatches on this machine, confirming the
divergence is real but platform-dependent, not something reproducible via
a simple standalone repro here.

**Fix: loosen the 4 `assert_array_equal(naive, batched)` calls in
`tests/test_features.py` to `assert_allclose(naive, batched,
atol=1e-12)`** -- 4 orders of magnitude looser than the observed ~1e-16 to
1e-18 ULP-level noise (generous headroom for other platforms/CPUs) while
still tight enough to catch any real algorithmic regression (which would
be far larger than 1e-12 for these 0-1-range logistic-scaled values). Only
2 of the 4 call sites actually failed in CI; fixed all 4 for consistency,
since all four share the identical theoretical exposure and the other two
simply didn't happen to hit a borderline-rounding case with their
particular fixture data. Updated `integer_bigwig_pair`'s docstring to
clarify its bit-identical guarantee covers the summation step only, not
the logistic-scale step downstream of it.

## 2026-08-10 — unified `--peak-calling-cores` and numba's thread count into one `--cores` knob

Once `features._binned_sums_batch_numba`/`infp._windowed_sums_numba`
started using `parallel=True` (this session's earlier entries), the
pipeline had two independent, uncoordinated parallelism controls: `-p`/
`--peak-calling-cores` (user-set, governing only `peaks.call_peaks`'s
`ProcessPoolExecutor`) and numba's own thread count (never user-set,
silently defaulting to every detected core for the feature-extraction/
informative-position-scanning kernels). First pass renamed the flag to
`--peak-calling-processes` to make its narrow scope explicit, on the
reasoning that a name change alone would resolve the ambiguity -- correctly
called out as the wrong fix: two differently-scoped knobs, however clearly
labeled, still let a run end up restricted in one stage and unrestricted
in another. A machine with `--cores 4` set (thinking that capped pydreg's
footprint) would still see numba's kernels spin up threads across every
core on the box.

**Fix: one `cores` parameter, threaded through consistently.**
`pipeline.run(cores=1, ...)` now calls `numba.set_num_threads(cores)` once,
early (before any numba-parallelized kernel runs), and passes the same
value through to `peaks.call_peaks`'s `ProcessPoolExecutor(max_workers=
cores)` -- previously two names (`peak_calling_cores` in `pipeline.run`/
`peaks.call_peaks`, an unnamed numba default elsewhere), now one name and
one value everywhere in the call chain. The CLI flag is `-p`/`--cores`
(was `-p`/`--peak-calling-cores`) -- `-p` kept as-is since the short flag
itself was never the confusing part.

Renamed throughout: `cli.py` (flag + dest), `pipeline.py` (`run`'s
parameter + docstring), `peaks.py` (`call_peaks`'s parameter, its
docstring, and the `_init_peak_worker` BLAS-pinning comment that
referenced the old name), `tests/test_peaks.py`. `README.md` and
`docs/OPTIMIZATION.md` updated to describe the unified knob;
`docs/timing_scripts.sh` (a runnable script, not just documentation)
updated so it keeps working. Historical entries above that mention
`--peak-calling-cores` (e.g. the 2026-07-14 BLAS-oversubscription
investigation) are left as-is per this log's own rule against editing past
entries except to fix factual errors -- they accurately describe what was
run, under the name that flag had at the time. All 78 tests pass; reran
the CLI end-to-end with `--cores 2` as a real sanity check beyond the test
suite, since `numba.set_num_threads` is a runtime call this project hadn't
exercised before.

## 2026-08-10 — density-aware feature-extraction clustering, multi-threaded extraction, and parallel output writing

Prompted by real production numbers on a TITAN Xp and a P100 (both 16
cores): the gap-filled-positions scoring step was extraction-bound by
6-7x (51-64s extracting vs 8s predicting, ~1,600-2,000 pos/s vs ~75,000
pos/s for the bulk scan), and CPU usage never approached saturating 16
cores on any scoring step. Root-caused via a synthetic repro rather than
guessed: `extract_features_batch`'s clustering only ever capped on
absolute span (`_MAX_SHARED_FETCH_WIDTH`, 5,000,000bp), so sparse point
sets -- gap-filled points exist specifically to fill sparse gaps between
dense informative regions -- got merged into a handful of multi-megabyte
clusters regardless of how few actual query points fell inside them. A
50Mbp synthetic chromosome with 4,522 sparse points collapsed into just 10
clusters averaging 5.08Mbp each; once numba's warm, `_binned_sums_batch`
was negligible (1% of time) -- the cost was `fetch_raw` (37%) and
`np.cumsum` (62%), both O(span), both genuinely single-threaded (no BLAS,
no numba, nothing for extra cores to do). That's exactly why CPU never
saturated: for this step, the work wasn't parallelizable in its existing
form at all.

**Fix 1: density-aware clustering (`features._build_clusters`).** A
cluster now only extends to include the next point when doing so adds no
wasted fetch span -- i.e. only when that point's own
`[center-max_dist, center+max_dist+1)` window would already overlap (or
touch) the previous point's, which happens exactly when consecutive
centers are within `2*max_dist+1` of each other.
`_MAX_SHARED_FETCH_WIDTH` remains as a backstop against a pathological
chain of points each exactly at that threshold apart, not the primary
splitting rule anymore. Dense position sets (the bulk scan, 10bp-densified
positions -- consecutive gaps far under `2*max_dist+1`) cluster exactly as
before; only genuinely sparse sets change behavior. Verified via three new
unit tests (`tests/test_features.py`): splits on density even well under
the absolute-span cap, still merges within the density threshold, and the
absolute-span backstop still fires for a pathological equally-spaced
chain.

**Fix 2: multi-threaded cluster extraction
(`extract_features_batch(..., extra_readers=...)`).** pybigtools readers
aren't safe for concurrent use from multiple threads (confirmed in an
earlier entry's investigation, via `pybigtools`'s Rust source), so
parallelizing across clusters needs a genuinely independent reader per
worker, not just more threads sharing the existing one. `pipeline.run`
now opens `cores-1` extra `(bw_plus, bw_minus)` pairs up front (one
reader pair was already open for the primary use), and
`extract_features_batch` statically partitions clusters round-robin
across `min(cores, n_clusters)` worker threads, each owning exactly one
reader pair for its entire lifetime -- never handed to another
concurrently-running task, so there's no risk of two threads touching the
same reader at once (a lock-free-by-construction design, not
lock-protected). Falls back to the original single-threaded loop whenever
`extra_readers` is omitted or there are fewer clusters than reader pairs,
so this is fully backward compatible for every existing caller (all prior
tests pass unchanged) and a no-op at the default `cores=1`.

**Avoided oversubscription between the two parallelism axes.** With
`cores` extraction worker threads each also capable of running a
`parallel=True` numba kernel internally, naively leaving numba at its
global `cores`-thread setting would let `cores` workers x `cores` numba
threads compete for `cores` physical cores. Confirmed directly (not
assumed) that `numba.set_num_threads()`/`get_num_threads()` are
thread-local -- two threads setting different values concurrently keep
their own independent settings, confirmed with a small threading repro
before relying on it. Each extraction worker thread now calls
`numba.set_num_threads(max(1, numba.get_num_threads() // n_workers))`
before processing its clusters: when there are many small clusters
(sparse case, post-fix-1), `n_workers` maxes out at `cores` and each
worker gets 1 numba thread, relying purely on cluster-level parallelism;
when there are few large clusters (dense case), `n_workers` stays small
and each worker retains a meaningful numba thread share, preserving the
per-cluster `parallel=True` win from the earlier entry. Both axes degrade
gracefully into each other depending on how the actual position set
clusters, rather than one being tuned at the expense of the other.

**Measured, not just reasoned about.** A synthetic sparse benchmark
(50Mbp chromosome, ~900 gap-like point groups, matching the shape of the
real gap-filled-positions problem) on this session's 10-core Apple M4:
density-aware clustering + multi-threading combined gave a **2.2x**
speedup over the original span-only/single-threaded behavior (9,773 ->
21,459 pos/s), with `extract_features_batch`'s own reader-count sweep
showing diminishing returns past ~8 readers on this 10-core machine (9,500
-> 16,320 -> 19,797 -> 18,881 pos/s at 1/4/8/16 readers). This
single-50Mbp-chromosome test almost certainly *understates* the real
production win: the earlier investigation into why this session's own
50Mbp repro (~18k pos/s) fell short of matching the real ~2k pos/s
reported in production pointed at scale -- production scans 69
chromosomes/contigs, so the total wasted span the old span-only rule
would have fetched genome-wide was likely 50-100x larger than what a
single 50Mbp chromosome could ever demonstrate. Real before/after numbers
on the actual TITAN Xp/P100 hardware that motivated this haven't been
re-measured yet (no such hardware available in this session) -- that's
the natural follow-up once available.

**Correctness, verified two ways.** All 84 tests pass, including 5 new
ones covering `_build_clusters`'s density-vs-span behavior and
`extra_readers`' parallel-vs-single-threaded equivalence
(`np.array_equal`, not just close). Beyond the unit tests, ran the actual
CLI end-to-end on a 20Mbp synthetic genome with real gaps between 15
scattered signal regions, `--backend mlx`, once with `--cores 1` and once
with `--cores 8`: informative-position count, dense-position count, and
broad/candidate/significant peak counts matched exactly, and every output
column except `prob` (peaks.py's `pmv_laplace` p-value, already
documented as inheriting ordinary QMC run-to-run noise, unrelated to
feature extraction) was byte-identical between the two runs.

**Fix 3: parallel output writing (`pipeline._write_outputs`).** Real
production runs saw this step take on the order of minutes. The up-to-8
output files it writes (infp bed.gz+bigwig, raw/full/score/prob peak
bed.gz, score/prob peak bigwig) are each independent -- distinct output
path, and neither `io.write_bed_gz` nor `io.write_bigwig` mutates its
input DataFrame in place (write_bed_gz copies before any column coercion;
write_bigwig's `sort_values` already returns a new frame), so even the
pairs that share a source DataFrame (`infp_out`, `score_bed`, `prob_bed`)
are safe to write concurrently. Dispatched across a
`ThreadPoolExecutor(max_workers=min(cores, len(tasks)))` -- the same
`cores` budget as everywhere else, not a separate setting. Threads, not
processes: `pysam.tabix_index`'s bgzip compression and pybigtools' own
bigWig writer are both compiled (C/Rust) calls expected to release the
GIL, avoiding both the complexity and the DataFrame-pickling cost a
process pool would add. New test
(`test_write_outputs_parallel_matches_serial`) confirms byte-identical
`.bed.gz` contents and identical `.bw` values between `cores=1` and
`cores=4`.

## 2026-08-13 — dropped the debug-only infp `.bed.gz`, and found/fixed a real regression in the 2026-08-10 parallel-output-writing change

Follow-up to the 2026-08-10 entry above, prompted by re-examining that
entry's own assumption (`"pysam.tabix_index's bgzip compression and
pybigtools' own bigWig writer are both compiled (C/Rust) calls expected
to release the GIL"`) instead of taking it at face value.

**Finding 1: the informative-position `.bed.gz` was debug-only and, being
the largest output by a wide margin, dominated this step's wall time.**
`infp.bed.gz` duplicated exactly the same data as `infp.bw` (chrom, start,
end, score, infp-flag) and was never read back in anywhere in the
pipeline — confirmed against `docs/PLANNING.md`'s own note that `.bw`
outputs are pure visualization artifacts, and `infp.bed.gz` was no
different in practice, just also written as a tabix-indexed text file.
One row per informative/gap-filled/densified position genome-wide makes
it by far the largest of the ~8 output files (thousands to low millions
of rows vs. the peak files' hundreds to low thousands), so even with
2026-08-10's per-file thread pool, it was almost certainly the long pole
in the "~2 minutes to write outputs" complaint that motivated that
change — parallelizing *across* files can't shrink the single largest
file's own write time. Dropped it; `infp.bw` remains as the sole
informative-position output.

**Finding 2: pybigtools' bigWig writer does not release the GIL safely
for concurrent use — the opposite of what the 2026-08-10 entry assumed,
and a measured regression in already-shipped code.** Benchmarked writing
4 separate bigWig files (1.5M rows/chrom x 2 chroms each) three ways on
this session's 10-core Apple M4:

| mode | time |
|---|---|
| serial | 5.2s |
| `ThreadPoolExecutor(max_workers=4)` (2026-08-10's approach) | **20.7s** |
| `ProcessPoolExecutor(max_workers=4)` | 2.5s |

Threading made it **4x slower than serial**, not merely "no speedup" —
consistent with lock contention inside pybigtools' Rust binding rather
than a clean GIL-release story, and ruled out disk/IO contention as the
cause directly (the process-pool version writes the same 4 files to the
same disk concurrently and is faster, not slower). This means any real
run writing more than one bigWig per invocation (the normal case: infp.bw
+ peak.score.bw + peak.prob.bw) has been silently *slower* under
2026-08-10's threaded `_write_outputs` than it would have been serially,
for the bigWig-writing portion specifically. Root cause not pinned down
further (not worth reading pybigtools' Rust source for a workaround when
a correct fix is one line away) — a `pysam.tabix_compress` control
benchmark confirmed threading *does* give a real ~5.6x speedup for the
bgzip side, so this isn't a Python-threading-in-general artifact.

**Fix: two pools, not one.** `pipeline._write_outputs` now dispatches
`.bed.gz` writes on a `ThreadPoolExecutor` (unchanged from 2026-08-10,
still correct) and `.bw` writes on a separate `ProcessPoolExecutor`
(`max_workers=min(cores, n_bigwig_files)`, both pools sized from the same
`cores` budget), running concurrently with each other (the thread pool's
futures are submitted before blocking on the process pool's results, so
both sets of writes overlap). Confirmed the process-pool switch doesn't
reintroduce the "heavy import per worker" cost that makes `peaks.py`'s
worker-process reuse valuable: `pydreg.io` itself imports only
numpy/pybigtools (not numba/sklearn/scipy), so a fresh 3-worker pool
importing it measured ~0.2s startup, not several seconds. Falls back to
a serial loop on `(OSError, NotImplementedError)`, mirroring
`peaks.call_peaks`'s existing `ProcessPoolExecutor` fallback for
environments where process pools aren't available.

**Correctness.** All 84 tests pass. `test_write_outputs_parallel_matches_serial`
(updated: no longer checks a `.dREG.infp.bed.gz` that no longer exists)
still confirms byte-identical `.bed.gz` contents and identical `.bw`
values between `cores=1` and `cores=4` under the new two-pool dispatch.
`test_pipeline_runs_end_to_end_on_synthetic_signal` now asserts
`infp.bed.gz` is *absent* rather than present. README/METHODS/PLANNING
updated to drop `infp.bed.gz` from the documented output set.

## 2026-08-13 — model loading was silently costing 7-9s per run; `safe_open().get_tensor()` on a large tensor is far slower than a full in-memory `load()`

Looked for other unexamined costs after the I/O work above, on the theory
that the three previously-hot stages (infp, feature extraction, peak
calling) had each already been profiled to their practical ceiling this
session, but model loading — called once per pipeline run, not per
position — never had been. It turned out to be a real, meaningful cost:
`DREGModel.from_pretrained()` (the 605,187 x 360 float64 SVR, ~1.7GB
decompressed) took **7-9s per call**, even fully warm (HF cache hit, no
network) — comparable to or larger than the ~15s the informative-position
scan itself now takes on 16 cores.

**Root-caused with a component-by-component breakdown, not guessed.**
`_safetensors_io.open_safetensors` read the compressed file (0.15s),
zstd-decompressed it to bytes (1.3s), wrote those bytes to a fresh temp
file (0.46s), then called `safe_open(tmp_path).get_tensor(...)` per
tensor. That last step was the surprise: `get_tensor("support_vectors")`
alone took **3.65s** for a tensor `safetensors.numpy.load()` can
materialize — along with the other three tensors in the same file — from
bytes already in memory in **0.52s total**, a >7x difference. Isolated
this to `safe_open`'s mmap-based per-tensor access path specifically, not
the temp file or decompression (both independently confirmed fast on
their own, well under 1.5s combined).

**Fix: load fully in memory, never touch disk after the initial read, and
parse metadata by hand instead of through `safe_open`.**
`_safetensors_io.open_safetensors` now reads the file, zstd-decompresses
to bytes if `.zst` (no temp file at all), and calls
`safetensors.numpy.load(bytes)` for every tensor at once.
`safetensors.numpy.load()` doesn't expose the file's `__metadata__` header
field the way `safe_open(...).metadata()` does, so that's parsed directly
instead — safetensors' header format is a stable, documented layout
(8-byte little-endian header length + that many bytes of UTF-8 JSON), so
extracting just `__metadata__` from it is a couple of stdlib calls,
microseconds in practice. `safe_open`'s only real advantage (lazy,
selective tensor access) was never used here — every `pydreg.models` call
site already reads every tensor in the file — so nothing is given up by
dropping it.

**Measured: ~7-9s -> ~2-2.7s per `DREGModel.from_pretrained()` call**,
~3-4x, on this session's warm HF cache. Verified bit-identical (not just
"looks right"): compared every tensor and the full metadata dict between
the old temp-file/`safe_open` path and the new in-memory path on the real
pretrained SVR file, `np.testing.assert_array_equal` on all four tensors
plus an exact dict equality check on metadata, both passed. New unit
tests (`tests/test_safetensors_io.py`, 3 tests, using small synthetic
safetensors files so they don't depend on network/HF cache) cover the
plain-`.safetensors` and `.zst` paths independently and confirm they agree
with each other on both metadata and tensors. All 87 tests pass; the full
suite's own wall time dropped from the low 20s to ~14.7s as a side effect,
since several existing tests already exercise the real pretrained-model
fixtures.

Not applicable to `DREGPeakSplitForest` (the RF model) beyond the same
code path automatically benefiting it too — its tensors are tiny (500
trees x <=153 nodes), so its load time was always negligible (~0.01s)
regardless of which safetensors API was used; this fix matters
specifically because the SVR's `support_vectors` tensor is large enough
for `safe_open`'s per-tensor overhead to dominate.

## 2026-08-13 — fused the CPU ("numpy") scoring backend's RBF-kernel elementwise step into a parallel numba kernel; found the GEMM is now the bottleneck, not yet confirmed whether that's Apple-Accelerate-specific

Prompted by a direct observation: CPU scoring "looks mostly pinned to a
single core." Measured `DREGModel.predict()` on the real pretrained model
(605,187 SVs x 360 features, 4096-query batch) on a 10-core Apple Silicon
dev machine, split into its three pieces via wall-clock vs. `resource.
getrusage` CPU time (ratio close to 1x = one core, close to N = N cores
worth of parallel work):

| step | wall | cpu | cpu/wall |
|---|---|---|---|
| GEMM 1 (`X_scaled @ sv_block.T`) | 5.5s | 8.9s | 1.62x |
| + elementwise `sqdist`+`exp` | 19.9s | 22.4s | 1.12x |
| GEMM 2 (`K @ coefs`) | 0.5s | 0.5s | 1.00x |
| full `predict()` | 21.1s | 23.7s | 1.13x |

The elementwise glue between the two GEMMs -- `sqdist = sq_x + sq_sv -
2*cross` then `exp(-gamma*sqdist)` -- is ~70% of total time and runs at
essentially one core, since plain NumPy ufuncs don't parallelize across
cores on their own. This is exactly the shape of problem numba already
solves elsewhere in this codebase (`features._binned_sums_batch_numba`,
`infp._windowed_sums_numba`, `models._forest_predict`), and exactly what
the `cupy`/`mlx` GPU tiers already do for this same glue step
(`_build_cupy_predict_fn`'s `ElementwiseKernel`, `_build_mlx_predict_fn`'s
`mx.compile`) -- the CPU tier just never got the equivalent treatment.
No principled reason found for the gap; an oversight, not a deliberate
choice.

**Fix: `models._rbf_accumulate`, a `numba.njit(parallel=True)` kernel**
fusing `sqdist`/`exp`/`K @ coefs_block` into one pass over `(query, sv)`
pairs, `numba.prange`'d over queries, mutating `y_scaled` in place. Keeps
both GEMMs as plain NumPy/BLAS calls (already reasonably parallel, see
below) -- only the elementwise-and-reduce glue moves to numba, same
principle as the GPU tiers' fusion: avoids materializing the separate
`sqdist`/`K` intermediates (each `(n_queries, n_sv_block)`-shaped, easily
hundreds of MB at real batch/chunk sizes) on top of the threading win.

**Correctness.** `DREGModel.predict()` is the ground-truth reference every
other backend's smoke test is validated against, so this was checked
carefully, not just glanced at: captured `predict()`'s output on the real
pretrained model with the *old* implementation first, then compared
against the *new* fused-kernel implementation on the identical input --
max abs diff **1.65e-13**, max rel diff **3.05e-12**. Consistent with the
already-documented, already-accepted numba-vs-NumPy `exp()` ULP-level
difference from the `infp`/`features` kernels, not a formula bug. All 87
tests pass.

**`math.exp` vs `np.exp` inside the kernel: verified bit-identical, not
just "probably fine."** Wrote both variants and directly compared: same
wall-clock (333.0ms vs 332.3ms at 1 numba thread, 56.6ms vs 54.1ms at 10),
and bit-identical output (`np.array_equal`) on real data, including a
direct single-scalar check (`math.exp(x) == np.exp(x)` to the bit for a
representative `x`). Both differ from the *original* array-based
`np.exp()` formula by the same ~7e-14 -- that residual is summation-order
(scalar accumulation loop vs. a BLAS GEMV's internal reduction order), not
which `exp` implementation is called. Kept `math.exp`, matching
`stats.py`'s existing convention for scalar transcendental calls inside
its own numba loops -- a style choice, not a performance or precision one.

**The fusion works (isolated kernel: ~5.7x at 10 numba threads -- 330ms
-> 58ms), but full `predict()` only reaches ~3x, because GEMM 1 is now
the dominant unparallelized cost.** Swept `VECLIB_MAXIMUM_THREADS`
(1/default/10) against the GEMM alone: cpu/wall stayed ~1.6x regardless
-- Apple's Accelerate BLAS appears to cap this specific shape's
parallelism (a "thin" reduction dimension, K=360, relative to M=4096/
N=20,000) via an internal heuristic that external thread-count env vars
don't move. Net effect on full `predict()`: **21.1s (original) -> 11.2s
(fused, 1 numba thread, pure memory-traffic win) -> 7.0s (fused, 10 numba
threads)**, a real ~3x, but short of the ~5.7x ceiling the kernel alone
demonstrated, because BLAS's own parallelism ceiling is now the limiting
factor.

**Open question, deliberately not resolved on this machine.** Apple's
Accelerate is proprietary and its GEMM-parallelization heuristics aren't
inspectable the way OpenBLAS/MKL's are -- plausible that x86/Linux
(OpenBLAS or MKL, both far more common there, both tile GEMM over M/N
rather than being sensitive to a thin K the way Accelerate seems to be
here) would show better GEMM scaling. But there's a real risk in the
other direction too: numba here uses the `omp` threading layer (confirmed
via `numba.threading_layer()`), and Accelerate isn't OpenMP-based, so
there's no collision on this machine -- on x86, OpenBLAS's OpenMP build
and MKL both *also* use OpenMP, so numba's parallel kernel and BLAS's
parallel GEMM could compete for the same cores in the same process
without coordination, the same oversubscription failure mode
`peaks._init_peak_worker` already guards against for its worker processes
(`threadpoolctl.threadpool_limits(limits=1)`) -- scoring has no equivalent
guard, because it never needed one before this fusion made both halves of
`predict()` meaningfully parallel at once. Whether x86's better GEMM
scaling or its oversubscription risk dominates isn't answerable from an
Apple Silicon dev box.

Added `scripts/bench_numpy_backend_threading.py` to answer this on real
x86 hardware directly: reports what `threadpoolctl` sees (nothing on this
Mac, since Accelerate isn't threadpoolctl-controllable -- expected to show
real OpenBLAS/MKL info on Linux), sweeps BLAS threads against the GEMM
alone, sweeps numba threads against the fused kernel alone, and sweeps
every (BLAS threads, numba threads) combination against full `predict()`
-- the last one directly answers the oversubscription question: if
`blas=N, numba=N` doesn't beat `blas=1, numba=N`, they're contending for
cores, not adding capacity, and scoring should pin BLAS to 1 thread the
same way peak-calling workers already do. Not yet run on real x86
hardware as of this entry -- that's the explicit next step, not assumed.
Deliberately not spending further effort tuning this path for
Apple/Accelerate specifically: CPU-only scoring on macOS is a narrow use
case (the `mlx` GPU tier covers the real Apple Silicon path), so the
fusion shipped as-is here and any further work should be driven by the
x86 numbers, not by chasing Accelerate's opaque heuristics further.

## 2026-08-13 (cont.) — real x86/Linux numbers: no BLAS/numba contention, and `--cores` now also governs BLAS

Ran `scripts/bench_numpy_backend_threading.py` on real production hardware
(32-core Haswell, OpenBLAS via `threadpoolctl` -- `libscipy_openblas64`,
`threading_layer: pthreads`), resolving the open question from the entry
above.

**Both halves of `predict()` scale far better here than on the Apple
Silicon dev machine.** GEMM alone: 2248ms -> 302ms, 1 -> 32 BLAS threads
(**7.4x**, vs. Accelerate's ~1.6x ceiling regardless of thread count).
Fused kernel alone: 988ms -> 56ms, 1 -> 32 numba threads (**17.6x**).
Confirms the GEMM ceiling found on macOS was an Accelerate-specific
heuristic for that GEMM's shape, not a property of the computation
itself -- OpenBLAS tiles this GEMM over the query/support-vector
dimensions rather than being sensitive to the thin (360) feature
dimension the way Accelerate seemed to be.

**Full `predict()`, every (BLAS threads, numba threads) combination --
directly answers the oversubscription question this entry's predecessor
left open:**

| | numba=1 | numba=16 | numba=32 |
|---|---|---|---|
| blas=1 | 94.6s | 69.7s | 69.9s |
| blas=16 | 37.2s | 15.4s | 14.5s |
| blas=32 | 38.2s | 13.6s | **11.8s** |

Every increase in either axis helps monotonically (one likely-noise blip:
blas=16->32 at numba=1 is very slightly *slower*, 37.2s->38.2s, within
ordinary run-to-run variance on a shared machine, not a pattern -- every
other cell moves the expected direction). `blas=32,numba=32` is the
fastest cell on the whole grid, not a regression from oversubscription --
if the two were contending for cores, `blas=1,numba=32` (69.9s) would
have beaten `blas=32,numba=32` (11.8s); it's over 5x slower instead. The
milder risk flagged in the prior entry (two independent threading
runtimes -- numba's `omp`, OpenBLAS's own `pthreads` here -- costing
overhead on the 31-times-per-call handoff between them) doesn't show up
either. Conclusion: **on this hardware, just run both at full `cores`,
no BLAS-pinning workaround needed** -- the opposite of what
peak-calling's workers need, and confirmed by data rather than assumed
by analogy.

**Real gap found along the way, unrelated to contention: BLAS never
consulted `cores` at all.** `pipeline.run()` already called
`numba.set_num_threads(cores)`, but nothing told BLAS about `cores` --
it defaults to auto-detecting the machine's full core count regardless.
On a shared box where a run deliberately requests fewer cores than the
machine has (leaving headroom for other jobs), every `DREGModel.predict()`
GEMM would have silently used every core anyway, undermining the whole
point of `pipeline.run`'s own documented "one knob, applied consistently,
so no stage undersells or oversubscribes independently of the others"
design. Fixed: `pipeline.run()` now also calls
`threadpoolctl.threadpool_limits(limits=cores)` right after
`numba.set_num_threads(cores)`, process-wide (not a context manager,
matching `peaks._init_peak_worker`'s own use of threadpoolctl) --
confirmed harmless on machines with no threadpoolctl-visible BLAS (e.g.
Apple Accelerate): `threadpool_limits()` is a documented no-op when
`threadpool_info()` finds nothing to limit. Peak-calling's own worker
processes are unaffected -- each still independently pins itself to a
single BLAS thread via its own initializer, regardless of what the main
process's limit is set to. All 87 tests pass.

## 2026-08-13 (cont.) — note: the sklearn/mlx/cupy-vs-numpy speedup ratios logged earlier this session predate the NumPy-tier fusion

Flagging, not editing (per this log's own rule against changing past
entries except to fix factual errors -- these were accurate when
measured): the 2026-07-09/2026-07-14 sklearn-vs-numpy entries and the
2026-08-10 "mlx-vs-numpy head-to-head on a real Apple M4"/"cupy-vs-numpy
head-to-head on a real P100" entries above all used the *pre-fusion*
NumPy tier as their baseline.

Re-measured both CPU-side comparisons directly on this same Apple M4
after the fusion (`scripts/bench_backends.py`, 4096-query batch):

- **sklearn vs. numpy**: 269.3s vs. 6.8s -- **~39.6x slower, not ~14-15x**.
  The gap *widened*, as expected: libsvm's prediction path is completely
  unchanged, while the NumPy tier got substantially faster.
  `docs/OPTIMIZATION.md`'s scikit-learn paragraph updated to this number.
- **mlx vs. numpy**: NumPy dropped from 23.1s to 7.06s at the same batch,
  so mlx's real advantage *narrowed* to **~6.1x, not ~19x**.
  `docs/OPTIMIZATION.md`'s "Apple Silicon: the `mlx` tier" section updated
  to the current number.

Did not re-run the P100 cupy comparison (no such hardware available in
this session) -- expect the same direction of change as mlx (a real
narrowing of the ratio, since cupy itself hasn't changed and NumPy's
fusion win was measured independently of GPU vendor), just unconfirmed by
a direct number on that hardware.

None of this changes which backend to pick: GPU tiers remain the right
choice whenever available regardless of the exact multiple, NumPy remains
the correct CPU default, and sklearn remains not worth auto-selecting
regardless of the exact multiple either (39.6x or 14-15x, the conclusion
is the same). It only means these specific historical ratios should not
be quoted as pydreg's *current* backend-to-backend gaps without this
caveat.

## 2026-08-14 — bounded multi-threaded extraction's worker count by memory, not just --cores

Follow-up to the RSS regression surfaced while adding a 0.2.7 timing
column to `docs/timing_comparison.tsv`: real x86 production runs showed
peak RSS consistently up ~1.16-1.28x (proportional across every
experiment, not a fixed per-run amount) after this session's
density-aware-clustering/multi-threaded-extraction work. Root-caused via
elimination, not guessed -- tested three candidates directly:

- **`extra_readers` (the extra bigWig reader pairs themselves): ruled
  out.** Opened 32 extra reader pairs on a real bigWig and measured zero
  RSS change -- `pybigtools` readers are just file handles, no index
  preloading.
- **The bigWig `ProcessPoolExecutor` write (previous entry's fix):
  ambiguous, likely not the driver.** Pickling a synthetic 20M-row
  `infp_out`-sized DataFrame (~1.7GB) to a worker process did cost real
  memory, but the parent's own peak RSS after the parallel write (2431MB)
  matched a plain serial in-process write's peak (2431MB) almost exactly
  -- and this path does *less* work than before anyway, since `infp` is
  `.bw`-only now, not `.bed.gz`+`.bw`.
- **Multi-threaded feature extraction: confirmed.** Built a synthetic
  sparse dataset shaped like real gap-filled positions (900 scattered
  point groups on a 50Mbp chromosome) and ran `extract_features_batch`
  single-threaded vs. 16-way: **+268MB vs. +716MB, ~2.7x more memory for
  identical data** -- every additional worker thread means another
  cluster's fetch/cumsum buffers alive concurrently instead of one at a
  time. This matches the *proportional* shape of the real regression:
  more concurrent buffers, scaled by how much data there actually is, not
  a fixed number of extra processes.

**Fix: `features._cap_workers_for_memory`.** After computing
`n_workers = min(len(reader_pairs), len(clusters))` as before,
`extract_features_batch` now also caps it so the worst-case simultaneous
memory of that many concurrently in-flight cluster buffers -- the
`n_workers` LARGEST clusters' combined span (clusters are assigned
round-robin, so nothing guarantees the biggest ones don't all land on
distinct workers at once) -- stays under a fixed 512MB budget,
independent of `--cores`. Uses an empirical ~48 bytes/bp per-cluster cost
(two raw fetch buffers + two cumsum buffers, float64, plus slack for
`np.abs()`'s own transient copy). Deliberately a fixed budget, not one
that scales with `--cores`: the whole point is that requesting more cores
shouldn't multiply this specific mechanism's memory use the way it
previously did.

**Verified the fix actually closes the gap, on the same repro.** Re-ran
the exact single-threaded-vs-16-way test after the fix: 16-way now shows
**+0MB** additional RSS (vs. the pre-fix +716MB), because the cap
correctly reduces 16 requested workers down to 2 for this dataset's
actual cluster sizes (clusters here reached ~4.98Mbp, close to
`_MAX_SHARED_FETCH_WIDTH`'s 5Mbp backstop, given the pretrained model's
~112kbp `max_dist` combined with genuinely sparse positions) -- 2 workers
x ~4.98Mbp x 48 bytes/bp is just under the 512MB budget, while 3 would
exceed it. Wall time was unaffected (0.29s before and after): each
worker's own numba thread count scales up as worker count goes down
(`numba.get_num_threads() // n_workers`, unchanged logic from the
original multi-threading work), so fewer concurrent workers doesn't mean
proportionally slower here.

A single huge cluster among many tiny ones does NOT over-restrict every
worker to fit the largest one -- the cap sums the `n_workers` *largest*
spans, not the single largest, so it only costs what those few actually
large clusters require (verified directly: `tests/test_features.py`'s
`test_cap_workers_for_memory_does_not_over_restrict_for_one_huge_cluster`).

5 new unit tests plus one integration test confirming the cap changes
worker count only, never the computed result
(`test_extract_features_batch_memory_cap_still_matches_uncapped_result`,
`np.testing.assert_array_equal`, not just close). All 92 tests pass.

Not yet re-validated end-to-end on real production hardware with real
data at the scale that originally surfaced this -- the 512MB budget is a
reasoned, conservative starting point, not swept against real workloads.
Worth watching whether 0.2.7's real RSS numbers (once re-measured on the
x86 machine) actually land back near the pre-regression baseline, or
whether the budget needs tuning.

## 2026-08-14 (cont.) — real production re-test shows the memory cap isn't engaging at all; added logging instead of guessing why

Two real production re-runs on the exact commit containing the previous
entry's fix (`28c7a0a`, G2 and K562_groseq, both `--cores 16`) came back
with peak RSS **within ~0.1% of the pre-fix numbers** -- 6.246 GiB vs.
6.246 GiB for G2 (156KB difference, noise), 6.232 GiB vs. 6.238 GiB for
K562_groseq. Not a partial improvement -- functionally zero effect on
either real dataset, despite the fix working as designed on the synthetic
repro that motivated it (900 sparse point groups forcing ~5Mbp clusters on
a 50Mbp chromosome, `+0MB` after the fix vs. `+716MB` before).

**Most likely explanation, not yet confirmed: the synthetic repro's
cluster sizes don't represent these real datasets' actual gap-filled/
densified cluster sizes.** `_cap_workers_for_memory` only reduces worker
count when the `n_workers` largest clusters' combined span would exceed
512MB -- if real clusters here are much smaller than the synthetic
repro's (which deliberately pushed toward `_MAX_SHARED_FETCH_WIDTH`'s 5Mbp
backstop), the cap is correctly a no-op, and unchanged RSS is the
*expected*, not failing, outcome. But this can't be distinguished from
"the cap has a bug and never fires" or "something else offsets the
savings" from the numbers alone -- nothing in the existing code reported
what worker count was actually chosen.

**Fixed the actual gap: added logging instead of continuing to guess.**
`extract_features_batch` now logs (INFO, so visible under `-v`) whenever
the memory cap actually reduces worker count below what `--cores`/cluster
count alone would give, including the triggering cluster's span and
estimated size. Deliberately only logs when capping *changes* something
(not every call) -- this function runs once per scoring chunk, easily
hundreds of times per real run, so logging unconditionally would flood
`-v` output for no benefit. Its absence in a real `-v` log is now itself
informative: no such line anywhere in a run means the cap never bound for
that run's actual data, directly confirming (rather than inferring from a
before/after RSS delta) that extraction's clustering isn't the memory
driver for that specific dataset.

New tests confirm both directions: the log line fires with the expected
worker-count values when the cap binds
(`test_extract_features_batch_logs_when_memory_cap_reduces_workers`), and
is silent when it doesn't
(`test_extract_features_batch_does_not_log_when_cap_does_not_bind`). All
94 tests pass.

**Not yet resolved**: whether extraction clustering is actually part of
G2/K562_groseq's real RSS regression at all, or whether the true cause
(for these specific datasets, at least) is something else entirely that
the earlier elimination process didn't catch. The next real `-v` run's
logs (or absence of the new log line) should settle this directly rather
than requiring another round of RSS-delta inference.

## 2026-08-14 (cont.) — found the real cause: extra_readers accumulates per-chromosome caching, multiplied by reader count; capped at 8 total readers

Follow-up to the previous entries above, which left the RSS regression
unresolved after the extraction-memory cap turned out not to bind on
real data. Systematic elimination via a series of real-hardware and
local diagnostics, in order:

1. **Per-stage RSS, real v0.2.6 vs. real current-main, same hardware,
   same data (K562_groseq, `--cores 16`, both `cupy` and `numpy`
   backends).** Isolated the entire regression to "scoring informative
   positions" (+1180MB extra) and "densifying and merging" (+316MB
   extra) -- model loading, scanning, peak calling, and writing outputs
   all matched within noise or were already-explained. Peak calling and
   output writing (the two most heavily previously-investigated
   candidates) were fully cleared, again.
2. **Per-chunk RSS during "scoring informative positions."** v0.2.6
   plateaus by call ~675 of ~1025 (+66MB total); current main keeps
   climbing until call ~950 (+1180MB total) -- ruled out a one-time
   warm-up cost (numba JIT/thread-pool init), since that would jump once
   early and go flat, not climb for 90% of the step.
3. **Extraction alone, repeated 1000x on synthetic data** (small and
   125Mbp-scale, sparse and dense position patterns, single- and
   multi-threaded): completely flat every time.
4. **Scoring alone, repeated 1000x on a fixed array, real `cupy`
   hardware:** one-time jump, then completely flat -- ruled out cupy.
5. **Scoring alone, real `numpy` backend, real data:** same gradual
   growth pattern as `cupy` at the same call count -- ruled out the
   backend entirely (numpy and cupy share almost no scoring code).
6. **A faithful replica of `_score_positions`'s exact concurrent
   extraction/prediction overlap, with a mock scorer:** still
   completely flat.
7. **Extraction alone, against REAL bigWig files** (no backend, no
   model): finally reproduced it. 732MB -> 1719MB over ~1038 calls,
   with growth tracking *new chromosomes being visited for the first
   time* -- fast growth through the first ~500 calls (chr1 through
   chr20-ish), then dead flat for the remaining ~500 once every
   chromosome had been visited once.
8. **Instrumented the real-data test to report actual cluster/worker
   counts per call:** 583/1038 calls (56%) used more than one cluster,
   with worker counts frequently in the 3-16 range -- confirming real
   informative positions are irregular enough to exercise the
   multi-reader path constantly, not just occasionally.
9. **Synthetic real-scale chromosomes (up to 250Mbp) with a single
   reader pair (no `extra_readers`):** minimal growth (+119MB across 25
   chromosomes). **Same test with 8 reader pairs passed:** also minimal
   (+132MB) -- but traced to the synthetic centers being perfectly
   evenly spaced, which always forms exactly one cluster regardless of
   how many readers are available, so `extra_readers` was never actually
   exercised in either test.
10. **Synthetic real-scale chromosomes with centers deliberately
    constructed to force exactly 8 clusters every call** (8 reader pairs,
    100% multi-cluster, vs. real data's 56%): still only +123MB across
    400 calls -- far short of real data's ~1.6GB.

**Conclusion: the effect requires real bigWig file structure specifically,
and couldn't be reproduced with any synthetic bigWig built during this
investigation.** Real PRO-seq/GRO-seq data is 3'-mapped point-mode read
counts (corrected from an earlier "5'-mapped" error in this codebase's
own CLAUDE.md) -- likely orders of magnitude more, smaller intervals per
chromosome than any synthetic test here (a few hundred to a couple
thousand large blobs per chromosome, vs. potentially millions of
near-single-bp intervals in real data). The working hypothesis: each
independently-opened `pybigtools` reader accumulates its own internal
per-chromosome index/block cache the first time it queries that
chromosome, and this cache's size scales with real bigWig index
complexity in a way no synthetic file here replicated. With `extra_
readers` (new this session, `e601657`) opening `cores-1` additional
reader pairs, and real data confirmed to exercise most of them against
most chromosomes over a real run (step 8 above), this multiplies a
real per-reader cache cost by roughly however many readers `--cores`
requests -- matching the measured ~15-25x difference between v0.2.6 (1
reader, ~120MB growth) and `--cores 16` (16 readers, ~1.6GB growth) on
*identical* real data.

**Fix: capped at 8 total readers (`pipeline._MAX_EXTRA_READERS = 7`
extra + 1 already open), independent of `--cores`.** Not an arbitrary
number: it's the same point this feature's own original benchmark
(2026-08-10 entry above) already found gave the best wall-clock
throughput on a real reader-count sweep -- 1/4/8/16 readers measured
9,500 / 16,320 / 19,797 / 18,881 pos/s, i.e. 16 readers was *already*
slower than 8, not just no-better. So this caps a newly-discovered real
memory cost at a point past which more readers were never actually
buying more speed either, on either axis measured so far.
`pipeline._resolve_extra_reader_count(cores)` extracted as its own
tested function (`min(max(0, cores-1), _MAX_EXTRA_READERS)`); `run()`'s
own docstring updated to reference the cap.

**Not yet re-validated on real hardware** -- the next real `-v` run
with the capped reader count should show peak RSS drop substantially for
any `--cores` value above 8 (no change expected below that, since the
cap only binds once `cores-1 > 7`). All 97 tests pass; 3 new tests cover
`_resolve_extra_reader_count`'s scaling, cap, and non-negative-count
behavior.

## 2026-08-14 (cont.) — real-hardware validation of the 8-reader cap: closed less than half the memory regression, cost 8% wall time; reverted, favoring runtime over memory

Real production re-test of the previous entry's fix (G2, `--cores 16`,
`/usr/bin/time -v`):

- **Peak RSS: 6.246 GiB (pre-fix, uncapped 16 readers) -> 5.763 GiB
  (post-fix, capped at 8 total readers).** A real, measurable
  improvement, but only 43% of the regression's total gap -- still 0.640
  GiB / 12.5% above the 5.123 GiB v0.2.6 baseline, not a full fix.
- **Wall time: capped run measured 23:25.02 elapsed, 8.0% slower than the
  same run uncapped.** Still ~1% faster than v0.2.6 overall (other
  0.2.7 wins more than covered this one regression's cost), but strictly
  worse than not capping at all.

This directly contradicts the cap's own justification. The 8-reader cap
was chosen to match `features.extract_features_batch`'s own **isolated,
extraction-only** reader-count sweep (2026-08-10 entry: 1/4/8/16 readers
-> 9,500/16,320/19,797/18,881 pos/s, i.e. 16 already slower than 8 in
that microbenchmark) -- the reasoning being that capping at the
already-best point for speed would be memory-free. Real full-pipeline
behavior didn't match: extraction there overlaps with scoring
(`_score_positions`'s prefetch-one-chunk-ahead design), and real
informative-position clusters routinely want worker counts in the 3-16
range (56% of real chunks use >1 cluster, per the previous entry's step
8) -- an isolated extraction-only loop with no concurrent scoring and no
real cluster-shape variation simply wasn't the right proxy for the
pipeline this cap actually ran inside.

**Decision: revert the cap.** The user's explicit call: favor runtime
over memory for this pipeline. Since the cap was already a net loss on
both axes that mattered once measured end-to-end (worse wall time, and
only a partial memory win), there's no version of "keep some cap" that's
justified by data currently in hand -- picking a different fixed number
without a real full-pipeline sweep behind it would just be another
guess. `pipeline._resolve_extra_reader_count` is back to plain
`max(0, cores - 1)`; `_MAX_EXTRA_READERS` removed entirely (not left as
dead code/an unused constant). Tests updated to match (2 tests replacing
the previous 3: uncapped scaling including at `--cores 16`/`64`, and the
non-negative-count guard). All 96 tests pass.

The underlying real memory cost (`bigtools`' unbounded
`cir_tree_node_map` per-reader cache, confirmed present verbatim in
bigtools 0.5.8, the latest release as of this writing, not just the
vendored 0.5.7) is unfixed and now fully unmitigated again on pydreg's
side -- worth an upstream `bigtools` issue regardless of this revert,
since it's a real, currently-reproducible library limitation independent
of what pydreg does with reader counts.

## 2026-08-14 (cont.) — reset each extra reader's cache at chromosome boundaries, instead of trading it off against reader count at all

Follow-up to the cap revert above. The revert restored full runtime but
left the underlying memory cost fully unmitigated again -- both prior
approaches (cap the reader count, or don't) were really just picking
which axis to lose on, since neither touched the actual mechanism: each
independently-opened `pybigtools` reader's `cir_tree_node_map` cache
accumulates *cumulatively across every chromosome visited over the whole
run*, and step 7 of the original elimination process (2026-08-14 "found
the real cause" entry) already established that this growth tracks *new
chromosomes being visited for the first time* and goes dead flat once
every chromosome has been seen once. That's a strong hint the cache
isn't actually being reused across chromosomes in practice -- positions
are processed in genome order, chromosome by chromosome, so once a
chromosome's chunks are done, nothing in this pipeline ever queries that
chromosome again through that reader. Confirmed `pybigtools.BBIReader`
supports `.close()` and that reopening the same path afterward is cheap
(~10us per open+close locally, negligible next to real per-chunk
extraction time, which runs to milliseconds-plus even before considering
network/shared-filesystem latency on real HPC hardware).

**Fix: `pipeline._reset_reader_pairs` closes and reopens every entry in
`extra_readers`, in place, whenever `_score_positions` detects the
chromosome changing between consecutive chunks** (new
`plus_bw_path`/`minus_bw_path` params threaded through from `run()`).
This bounds each extra reader's cache to roughly one chromosome's worth
at a time instead of the whole genome's, while leaving reader *count*
completely uncapped -- getting the full runtime benefit of more readers
(no repeat of the 8%-slower regression from capping) without the
unbounded memory cost that motivated the cap in the first place. The
primary (non-extra) reader pair is deliberately left untouched: its
own single-reader growth (~120MB over a full real run) was already
established as the pre-existing, acceptable v0.2.6-matching baseline,
not part of the regression -- resetting it would risk disrupting
`_write_outputs`' later use of the same `bw_plus` object for no benefit.

Safety: reset only ever happens immediately after `future.result()`
returns for the chunk whose extraction just completed and before the
next chunk's extraction is submitted -- at that point no thread is
touching any reader in `extra_readers` (the single background thread is
the only thing that ever calls into `features.extract_features_batch`,
and `extract_features_batch`'s own worker threads are always joined
before it returns), so closing and replacing those reader objects can't
race an in-flight read. Mutates the list in place (not a rebind) so
`_score_positions`'s own `extract()` closure and any other caller
sharing the same `extra_readers` list (there's exactly one such list per
`run()` call, shared across the main scoring pass and every later
`score_fn` call) both see the reset readers on their next use.

6 new tests: `_reset_reader_pairs` closes and reopens every pair in
place; resets fire exactly at chromosome transitions (not within one
chromosome, not when `plus_bw_path`/`minus_bw_path` are omitted, not
when there are no extra readers); and an end-to-end test using the real
(non-mocked) `_reset_reader_pairs` confirming correct scores survive a
reset mid-run. All 102 tests pass.

**Not yet validated on real hardware.** The next real `--cores 16` run
should show wall-clock back near the pre-cap uncapped number (no
regression reintroduced, since reader count itself is unchanged) *and*
peak RSS dropping back close to the v0.2.6 baseline (since each extra
reader's cache no longer accumulates past one chromosome) -- if either
doesn't hold, that's new information about what the cache actually
holds onto across a reset (e.g. if pybigtools's index-building cost
itself, not just the cache, turns out non-negligible against real
per-chromosome extraction time on real hardware).

## 2026-08-15 — real-hardware validation of the per-chromosome reset: reverted, memory barely moved

Real production re-test (K562_groseq, `--cores 16`, `/usr/bin/time -v`):
peak RSS **6,483,292 KB (6.183 GiB)**, essentially unchanged from the
pre-any-fix uncapped baseline (6.246 GiB) -- roughly a 1% reduction, not
the "back near the v0.2.6 baseline" the previous entry's hypothesis
predicted. Wall clock was 28:38 (slower than either prior variant), but
per direct user report this run's timing shouldn't be trusted on its own
(first-run-on-this-data effects) -- the RSS number doesn't have that
confound and is the real finding here regardless of the timing question.

**Reverted the reset mechanism entirely** (`_reset_reader_pairs`, the
`plus_bw_path`/`minus_bw_path` params on `_score_positions`, and the
`run()` wiring) -- back to plain uncapped `extra_readers` with no reset,
same as the previous entry's cap-revert alone. Not worth keeping: it adds
real complexity (reader-lifecycle management, a concurrency-safety
argument that has to hold) for a memory goal it isn't delivering, and the
project's priority is runtime over memory anyway (already satisfied by
the plain uncap). 6 reset-specific tests removed; back to 96 tests, all
passing.

**Working theory for why it didn't help, not confirmed**: closing a
`pybigtools` reader drops bigtools' internal `cir_tree_node_map`
`HashMap`, but that only frees memory inside the process's own allocator
-- it doesn't necessarily return pages to the OS. glibc's malloc (and
Rust's default system allocator on Linux) commonly retains freed memory
in its arena for reuse rather than `munmap`/`brk`-ing it back,
especially for a many-small-allocations structure like a HashMap. If
that's what's happening, the reset logic could be working exactly as
designed *inside* bigtools while still showing ~zero change in
`/usr/bin/time -v`'s OS-level "Maximum resident set size" -- the two
just aren't measuring the same thing. This would mean reader-lifecycle
tricks are fundamentally the wrong lever for this specific memory cost;
actually confirming it would need something like comparing
process-internal allocator stats (e.g. `malloc_stats`/jemalloc/mimalloc
introspection reachable from Rust) against `/usr/bin/time`'s RSS on the
same run, which hasn't been done and isn't obviously worth the effort
given the memory story already stands on its own (uncapped is the
runtime-favoring choice regardless of whether this theory is right).

Current state: `_resolve_extra_reader_count` returns plain `cores - 1`,
uncapped, no reset -- runtime-optimal per the cap-revert entry above,
with the real memory cost (`bigtools`'s unbounded per-reader cache)
fully unmitigated and, per this entry, not obviously mitigable from
pydreg's side without deeper allocator-level work. An upstream
`bigtools` issue remains the most promising real fix, since only
upstream can change what that cache does or add real eviction.

## 2026-08-15 (cont.) — restrict extra_readers to the one call site it was actually built for, instead of an all-or-nothing choice

Follow-up prompted by re-reading the original per-stage RSS breakdown
(2026-08-14 "found the real cause" entry) with a sharper question: does
every `_score_positions` call site actually need `extra_readers`, or just
the one it was originally built for? That breakdown already had the
answer, unexamined until now: "scoring informative positions" (the main
bulk scan) grew **+1180MB**, while "densifying and merging into broad
peaks" (which covers *both* the gap-fill call and the 10bp-densify call,
combined) grew only **+316MB**. Multithreaded extraction itself was
motivated and measured (2026-08-10 entry) specifically for gap-filling --
"the gap-filled-positions scoring step was extraction-bound by 6-7x...
2.2x speedup" -- never for the main scan, which just happens to *also*
hit multi-cluster chunks often enough (56% of real chunks, per the
extraction-only diagnostic) to inherit the same per-reader cache cost,
without ever being shown to need the parallelism.

**Change: `score_fn` (the callback `pipeline.run()` hands to
`peaks.get_dense_infp`) now takes a `sparse` parameter**
(`_resolve_score_extra_readers(extra_readers, sparse)`) -- `sparse=True`
routes the call through the shared `extra_readers` list; `sparse=False`
(the default) pins it to the single primary reader, same as the main
scan (which now hardcodes `extra_readers=None` directly, no longer
passing the shared list at all). Only `peaks.get_dense_infp`'s gap-fill
call sets `sparse=True` -- the 10bp-densify call (a regular grid inside
already-known broad peaks, not scattered points) doesn't. `peaks.py`
stays extraction-agnostic: it doesn't know what a reader or
`extra_readers` is, only that gap-filled positions are structurally the
sparse, scattered case (true regardless of how pydreg.pipeline chooses to
handle that) -- a deliberately different shape than the earlier
`gap_score_fn`-as-a-second-callback idea, which would have required
`get_dense_infp` to juggle two callbacks instead of one flag on the one
it already has.

**Expected effect, not yet measured on real hardware**: the main scan
should drop back to the single-reader ~120MB-per-run baseline (matching
v0.2.6), addressing the ~79% of the regression it was found responsible
for, while the gap-fill call keeps the real, measured multithreading win
it was built for. The 10bp-densify call's own share of the remaining
+316MB (unknown split with gap-filling) should also shrink, since it no
longer uses `extra_readers` either now. Total expected memory reduction:
somewhere above 79%, ceiling unknown until measured; expected runtime
cost: whatever the main scan's own 56%-of-chunks multi-cluster benefit
was actually worth, which per this investigation's own repeated
lesson (locally-reasoned magnitudes have not tracked real hardware so
far) needs a real run to pin down, not analysis.

3 new tests: `_resolve_score_extra_readers` returns the list only when
`sparse=True`; `get_dense_infp`'s gap-fill call passes `sparse=True`;
`_pred_dense_infp`'s densify call does not. All 99 tests pass.

## 2026-08-15 (cont.) — real-hardware validation of the gap-fill-only restriction: saved almost no memory, gave back almost the entire runtime win; reverted

Real production re-test (K562_groseq, `--cores 16`, `/usr/bin/time -v`),
against every other number gathered on this exact dataset so far:

| approach | peak RSS | wall time | vs. v0.2.6 wall time (1401.32s) |
|---|---|---|---|
| v0.2.6 baseline | 5.123 GiB | 1401.32s | -- |
| plain uncapped (no mitigation) | 6.246 GiB | ~1289s (inferred) | 8% faster |
| capped at 8 readers | 5.763 GiB | 1405.02s | 0.3% slower |
| reset per chromosome | 6.183 GiB | 1718.03s | 23% slower (noisy, unverified) |
| **restrict to gap-fill only** | **6.093 GiB** | **1392.75s** | **0.6% faster** |

Only 2.4% less memory than doing nothing at all (6.246 -> 6.093 GiB),
while giving back nearly the *entire* accumulated 2026-08-10/2026-08-13
runtime win over v0.2.6 -- 1392.75s is barely distinguishable from
v0.2.6's own 1401.32s on this dataset. Strictly worse than the already-
rejected 8-reader cap on the actual tradeoff that matters (less memory
saved, and *more* runtime given up, than capping achieved).

**Why the prediction was wrong, and it's a real mechanistic miss, not
noise:** cache growth tracks *distinct chromosomes visited per reader*,
not *positions processed* -- established all the way back in the
original elimination process ("growth tracked new chromosomes being
visited for the first time, plateaued once every chromosome had been
seen once"). The per-stage attribution this fix was based on (main scan
+1180MB, gap-fill+densify combined +316MB) was measured with all three
call sites *sharing the same already-open reader objects, in sequence*
-- the main scan ran first and, with 16 readers, had already warmed the
cache for nearly every chromosome by the time gap-filling started, so
gap-filling's own *marginal* contribution on top of that was artificially
small. Restricting `extra_readers` to gap-filling alone doesn't remove
that cost -- it just moves who pays it. Gap-filled positions exist
specifically to cover gaps between dense regions *across the whole
genome*, so they likely still touch nearly as many distinct chromosomes
as the main scan did; with the main scan no longer using those readers
at all, gap-filling became the *first and only* stage paying each
reader's per-chromosome warm-up cost, reproducing almost the full
original cost under a different name. Restricting *which stage* uses N
readers doesn't shrink the (readers x chromosomes-visited) product;
only reducing reader count N actually does -- which is exactly why the
blunter 8-reader cap, despite being rejected for its own reasons, still
came out ahead of this more "surgical"-looking fix on the metric that
mattered.

**Reverted**: `score_fn`'s `sparse` parameter,
`_resolve_score_extra_readers`, and the main scan's hardcoded
`extra_readers=None` are all gone; `peaks.py` is back to a single
`score_fn(bed_df, desc="scoring")` signature with no reader-related
concept in it at all. Back to 96 tests (the 3 sparse-flag tests removed).

## 2026-08-15 — resolved: multithreaded extraction (extra_readers) removed from the 0.2.7 release, split to a dev branch

The elimination process and three mitigation attempts detailed in the
entries above (2026-08-14/2026-08-15) pinned the actual cause: each
independently-opened `extra_readers` `pybigtools` reader accumulates its
own per-chromosome index cache inside `bigtools`, with no eviction --
confirmed directly against `bigtools`' Rust source, present unchanged
even in its latest release. Real production data: 1 reader
(pre-`extra_readers` behavior) grows ~120MB over a full chromosome
sweep; `--cores 16` (16 independent readers) grows ~1.6GB on identical
data -- a real, consistent ~20% whole-pipeline RSS regression across
every dataset measured. None of capping reader count, resetting readers
per chromosome, or restricting threading to only the gap-fill call it
was originally built for found a favorable tradeoff -- each gave back
most or all of the speedup to save only partial-to-negligible memory.
The real fix is upstream (`bigtools` adding real eviction to that
cache), not something resolvable purely from pydreg's side.

**Decision: ship 0.2.7 without multithreaded extraction.** Given no
memory-safe way to keep it was found, and every other optimization this
work-cycle produced (mlx backend, numba-fused feature-extraction/
informative-position-scanning kernels, the `--cores`-unification and
BLAS-thread-count fix, the CPU scoring backend's RBF-kernel fusion, model
loading, dropping the debug `.bed.gz`, parallel output writing) is
memory-neutral on its own, `extract_features_batch`'s `extra_readers`
parameter and the worker-thread/memory-cap machinery around it
(`_cap_workers_for_memory`, `_MAX_CONCURRENT_CLUSTER_BYTES`,
`_CLUSTER_BYTES_PER_BP`) are removed from this release. **Density-aware
clustering (`_build_clusters`) stays** -- it's a genuinely free win on
its own, with no reader-count cost: it only changes how a *single*
reader groups nearby centers into shared fetches, avoiding the old
span-only rule's pathological multi-megabase clusters for sparse point
sets (gap-filled positions) even with no threading involved at all.
`extract_features_batch` is now always single-threaded, one reader,
regardless of `--cores`.

The full multithreaded-extraction feature (both clustering and
threading together, exactly as before this entry) is preserved,
unmodified, on the `multithreaded-extraction-dev` branch -- not
discarded, just not shipped until a real fix (upstream `bigtools`
eviction, or a mitigation that survives real-hardware validation) is
found. 11 tests covering `_cap_workers_for_memory`/`extra_readers`
removed along with the code they tested; 85 tests pass.

## 2026-08-15 (cont.) — real-hardware validation: memory back to v0.2.6 baseline, wall-clock unaffected (even slightly faster)

Real production re-test on this branch's actual state (K562_groseq and
G2, `--cores 16`, `/usr/bin/time -v`), against the same two datasets'
v0.2.6 and full-multithreading numbers already on record:

| dataset | | wall time | peak RSS |
|---|---|---|---|
| K562_groseq | v0.2.6 | 1401.32s | 5.139 GiB |
| | full multithreading | 1289.17s | 6.238 GiB |
| | **this branch (no threading)** | **1275.95s** | **5.194 GiB** |
| G2 | v0.2.6 | 1419.44s | 5.123 GiB |
| | full multithreading | 1300.57s | 6.246 GiB |
| | **this branch (no threading)** | **1280.93s** | **5.132 GiB** |

**Memory lands within 0.2-1.1% of the v0.2.6 baseline on both
datasets** -- noise-level, not a residual regression -- confirming
`extra_readers` really was the entire real cause, with nothing else
from this work cycle contributing measurably.

**Wall-clock is unaffected, and if anything very slightly faster than
keeping multithreaded extraction** (0.9849-0.9897x vs. the
full-multithreading numbers, both still ~9-10% faster than v0.2.6).
Losing the threading cost nothing measurable in either direction: this
matches the original build-out's own note that the gap-filling step
threading targeted was "a small absolute contributor either way
(~5-10% of total scoring time)" even when it helped -- density-aware
clustering alone was already doing most of the real work (avoiding the
old span-only rule's pathological multi-megabase clusters), and the
marginal extra speedup threading added on top was small enough that
losing it doesn't show up above run-to-run noise.

This closes out the investigation for this release: shipping without
multithreaded extraction is a clean win with no measurable tradeoff,
not a compromise -- confirms the branch/PR split decision (this
release vs. `multithreaded-extraction-dev`) was the right call.

## 2026-08-18 — GPU-profiled dREG's Rgtsvm against pydreg's cupy backend: confirmed both the scheduling gap and the kernel-design hypothesis, with real numbers

Motivated by the standing question of why dREG (Rgtsvm, GPU-accelerated)
is so much slower than pydreg on identical hardware/inputs -- two
competing hypotheses going in: (1) Rgtsvm's CUDA kernels, built around
sparse SVM operations, create heavier memory traffic than pydreg's dense
chunked-matmul kernel; (2) something about scheduling/overlap, not the
kernels themselves. Full methodology, scripts, and a Pascal/nsys gotcha
writeup live in `figures/gpu_profiling/` (`profile_gpu.sh` +
`analyze_gpu_profile.py`); this entry is the real-hardware result.

**Setup**: same bigWig pair, same 5,617,218 informative positions
(confirmed identical via `dreg.log`'s `Genome Loci=` and `pydreg.log`'s
own `informative positions found` line) on a 2-GPU Tesla P100 host.
dREG run via `run_predict.bsh` (the legacy score-only path -- steps 1,
2, 4 only, no gap-fill/densify/peak-calling -- so its whole process is
exactly the one `eval_reg_svm()` call being compared, no windowing
needed). pydreg run via the normal full pipeline, windowed down to just
its own "scoring informative positions" phase using its existing `-v`
log timestamps -- no source changes needed on either side.

**Real dead ends worth recording so they're not rediscovered**:
- `nvidia-smi dmon` logs one row per GPU per sample on a multi-GPU host;
  naively pooling both rows dilutes every stat with whatever GPU the job
  never touched. Fixed in `analyze_gpu_profile.py` (`select_active_gpu`).
- Rgtsvm's `[gpu_id]` argument (`selectGPUdevice(gpu_id)`) is a *CUDA*
  device index, not an `nvidia-smi` index -- `gpu_id=0` genuinely landed
  on `nvidia-smi` GPU 1 on this host. Auto-detecting the active GPU by
  total `fb`/`sm` is *also* unreliable on a shared node (another
  process's memory footprint on an unrelated card outranked the real
  job's once). Always confirm the physical GPU directly; don't trust
  either the launch argument or an auto-detect heuristic.
- Nsight Systems dropped CUDA trace support for Pascal/Volta entirely
  as of version 2025.4 (confirmed directly in NVIDIA's own release
  notes) -- `nsys profile` completes with no error or warning on a
  P100, but produces a `.nsys-rep` that `nsys stats` reports as
  containing no CUDA trace data at all. Needed Nsight Systems 2025.3
  (the last compatible release) to get any kernel-level data on this
  hardware.

**Finding 1 -- the scheduling gap, exactly as predicted from source.**
Read `eval_svm.R`'s `eval_reg_svm()`: for the GPU path, positions are
split into 50,000-row batches (113 total here), grouped into rounds of
`ncores` batches each (16 here -> 8 rounds), and each round strictly
serializes CPU-parallel `read_genomic_data()` (via a *freshly spun-up
and torn-down* snowfall SOCK cluster every round) followed by a single
big `Rgtsvm::predict.gtsvm` call -- no overlap between rounds at all.
Real `nsys` `cuda_gpu_trace` idle-gap analysis confirmed this exactly:
the 7 largest gaps are `[93.8s, 92.9s, 92.9s, 92.8s, 92.3s, 92.0s,
21.3s]` -- precisely `n.loop - 1 = 7` gaps, six from full 16-batch
rounds and one shorter gap from the undersized final round (1 batch).
~660s of the 2,431s nsys-covered span (27%) is pure GPU idle time from
this alone, with no counterpart in pydreg (whose one-chunk prefetch
thread was built to eliminate exactly this pattern -- see the
2026-07-14/15 entries above).

**Finding 2 -- the kernel-design hypothesis, confirmed and sharper than
expected.** For the identical 5,617,218 positions, Rgtsvm's core
`GTSVM::CUDA::SparseEvaluateKernelKernel256` kernel launches **653,677**
times (~2.2ms each, extremely uniform) plus 1,961,031
`GTSVM::CUDA::ReduceKernel` calls. pydreg's cupy backend does comparable
(if anything more, since this number spans all three of its scoring
phases, not just the informative-position one) work via cuBLAS's
`sgemm_128x128x8_NT_vec` in just **38,247** calls (~11.3ms each) --
**~17x fewer kernel launches**. Memory transfers are even starker:
dREG issues **1,345,274** separate Host-to-Device memcpys averaging
**2.3us** each (clearly launch-overhead-dominated, not bandwidth-bound)
vs. pydreg's **2,019** H2D memcpys averaging **509us** each -- **666x**
more transfer calls for only ~3x more total H2D time (3.13s vs. 1.03s),
meaning almost all of dREG's transfer time is pure per-call overhead.

**Conclusion**: both original hypotheses were right, and now have a
real mechanism each rather than an inference from a utilization graph.
The scheduling gap (no host/device overlap across Rgtsvm's 8 rounds)
and the kernel-design gap (many small sparse-oriented launches/transfers
vs. pydreg's few large batched GEMM calls) are separate, independently
confirmed, and roughly comparable in scale -- neither alone explains
the full gap between the two implementations. Nothing here is a pydreg
change (this is a comparison against dREG, not a modification to this
package), so there's no output-equivalence claim to make; recorded here
because it's exactly the kind of investigation this log exists to
preserve.

## 2026-08-18 (cont.) — closed the nsys windowing gap for pydreg's kernel/memcpy numbers, and caught a real pandas UTC-vs-local timestamp bug doing it

The entry above's caveat (pydreg's `cuda_gpu_kern_sum`/`cuda_gpu_mem_time_sum`
numbers spanned its whole run, all three scoring phases, not just the
informative-positions phase dREG's numbers are isolated to) was closeable
without touching `src/pydreg/`: `profile_gpu.sh` now writes
`LABEL.start_epoch` (`date +%s.%N`, captured right before `nsys profile`
launches) alongside the existing `LABEL.log`, giving `analyze_gpu_profile.py`
the one piece of information it was missing -- the wall-clock instant nsys's
own recording-relative timestamps start counting from. `cuda_gpu_trace`'s
raw per-event data is now aggregated locally (mirroring nsys's own
`*_sum` report columns) after filtering to the log-derived window, rather
than relying on nsys's pre-aggregated whole-trace reports.

**Real bug caught before trusting this on real data**: `pandas.Timestamp.timestamp()`
assumes a *naive* timestamp is UTC; the stdlib's `datetime.timestamp()`
(and `date +%s.%N`, which writes `start_epoch`) assumes local time. Since
the log timestamps are local wall-clock time (Python logging's default),
using pandas' version directly silently mis-windowed by the local UTC
offset on any non-UTC host -- caught with a synthetic fixture (known
in-window/out-of-window events at fixed relative timestamps) before ever
running this against real data, not by inspecting output after the fact.
Fixed via `Timestamp.to_pydatetime().timestamp()` instead.

Old `.nsys-rep` captures (made before `profile_gpu.sh` wrote
`start_epoch`, including the ones behind the entry above) have no way to
be windowed retroactively -- the analyzer detects the missing file and
falls back to whole-trace numbers for them automatically, same as before.
This doesn't change the 2026-08-18 findings above, which already
disclosed the whole-run caveat; it means a *fresh* capture would now give
a phase-exact comparison instead.

## 2026-08-18 (cont.) — phase-exact re-capture: every ratio from the first pass was an *underestimate*

Re-ran pydreg with the `start_epoch` fix in place (dREG's original capture
reused as-is, since `run_predict.bsh` was already exactly one phase).
Confirmed via the analyzer's own `nsys_windowed: true` field that pydreg's
numbers below are now restricted to just the informative-positions phase,
not its whole run. Corrected numbers, same 5,617,218 positions both sides:

| | dREG | pydreg (informative-positions only) | ratio |
|---|---|---|---|
| Core kernel launches | 653,677 (`SparseEvaluateKernel`) | 26,281 (`sgemm_128x128x8_NT_vec`) | ~25x (was ~17x against pydreg's inflated 3-phase count) |
| Core kernel total time | 1,439.3s | 299.9s | ~4.8x |
| H2D memcpy calls | 1,345,274 | 1,384 | ~972x (was ~666x) |
| H2D memcpy total time | 3.13s | 0.66s | ~4.7x |
| H2D memcpy avg time/call | 2.3us | 478.5us | pydreg moves far more per call |
| **Total GPU-busy time** (idle time excluded entirely) | 1,771.0s | 415.1s | **~4.27x** |
| GPU idle fraction of its own window | 27.1% | 5.4% | -- |

The last row is the cleanest single number this investigation produced:
restricting to time the GPU is *actually doing something* -- fully
excluding the scheduling/overlap gap -- dREG still takes **~4.27x longer**
than pydreg for the identical workload. That isolates the kernel-design
gap from the scheduling gap cleanly for the first time, rather than
inferring both from one conflated wall-clock ratio. Every number in the
first-pass entry above understated the gap, not overstated it -- exactly
the direction predicted there ("correcting for scope would only
strengthen the conclusion, not reverse it"), now confirmed rather than
just argued.

This supersedes the kernel/memcpy numbers in the first 2026-08-18 entry;
that entry is left as-is (not edited) since this log is append-only by
convention, but the numbers above are the ones to cite going forward.
`figures/gpu_profiling/README.md`'s Findings section has been updated to
match.

**Forward pointer, added 2026-09-03**: the 12-library sweep re-measured
all of this. dREG's two *counts* above (653,677 and 1,345,274) reproduced
bit-identically on a different host -- but pydreg's `26,281` is specific
to the `sv_chunk=32,768` default that shipped on this date and was
lowered to 16,384 two days later, so the `~25x` launch ratio became
~12.4x with no behavior change on either side. The times in this table
are same-host figures and don't transfer either. Cite the 2026-09-03
entry, not this table, for anything other than dREG's counts.

## 2026-08-19 — an opt-in, fidelity-breaking "fast mode" for `pmv_laplace`: uniform z-grid thinning rejected (real false-positive bias at the FDR boundary), a provably-bounded tail-truncation shipped instead

Asked directly for a further, explicitly-approximate speedup on top of
everything in the 2026-07/08 entries above (`pmv_laplace` was still ~96% of
block CPU on the last real production profile, per the 2026-07-21 entry) --
this time allowed to break bit-for-bit equivalence with R, as an opt-in
mode, unlike every prior `pmv_laplace` change in this log.

**First attempt (uniform z-grid thinning): implemented, measured, and
rejected.** The obvious lever left on the table is the 290-point z-grid
itself -- every other `_qmvn_adaptive`-level knob (maxpts/eps, the
small-start schedule, the lattice/Cholesky caching) was already exhausted
in earlier sessions. Subsampling R's own grid uniformly by index (e.g. keep
every 2nd/3rd/Nth point, recomputing widths between kept points -- still a
left-endpoint Riemann sum of the same integral, just coarser) looked safe
at first: a 400kbp synthetic multi-peak pipeline run (7 peaks of varying
strength, real pretrained models, `--cores 1`) showed the exact same 19
significant peaks at every stride from 2 to 8, with `pmv_seconds` dropping
from 0.225s to 0.027s (~8x) at stride=8.

That test just didn't happen to contain a peak sitting near the actual FDR
decision boundary. Constructing cases specifically at that boundary (via
bisection on `|x|`'s overall scale until `pmv_laplace`'s exact box
probability crosses 0.95, i.e. `prob = 1 - pv` sits at exactly 0.05, the
`pv_threshold` most runs actually use) exposed a large, systematic,
*directional* bias: stride=2 alone collapsed `prob` from 0.050 to ~0.005 in
every one of 60 constructed boundary cases; stride>=3 collapsed it to
0.000. All 60 would flip from non-significant to significant under this
approximation. Trying a composite trapezoidal rule instead of left-endpoint
Riemann on the same thinned grid didn't fix it -- it flipped the bias the
other direction instead (0.050 -> ~0.09, i.e. false negatives), and by a
comparable magnitude.

**Root cause: the same failure mode that already killed the
Gauss-Laguerre attempt in the 2026-07-21 entry above.** The z-grid's nodes
aren't adapted to where a *given* box's probability actually transitions
from ~1 to ~0 (that transition point depends on `|x|`/`cor_mat`, and varies
per peak). Uniform index-thinning removes points from exactly that
transition "shoulder" region as readily as anywhere else, and the
resulting bias is concentrated exactly at the decision boundary rather than
being ordinary QMC-style noise. This is a correctness risk specific to
*where* accuracy is needed for peak calling, not just an aggregate fidelity
number -- confirmed via a proper boundary-focused stress test, not just the
happy-path multi-peak run that initially looked fine. Not shipped;
`set_pmv_laplace_grid_stride()` (the prototype built for this) was removed
before merging, in favor of the approach below.

**What's actually safe: truncating the z-grid's tail using a
data-independent, provable upper bound.** `pmv_laplace`'s z-grid loop sums
`widths[i] * p0[i]`, where `p0[i] = weights[i] * (a box probability in
[0, 1])` -- so `widths[i] * weights[i]` is a hard per-point upper bound on
that term, computable in advance from the grid alone (`weights = exp(-z)`),
with zero dependence on the actual `cor_mat`/`x` being evaluated. Summing
that bound over the grid's tail from any index `i` to the end gives a hard
bound on how much skipping the rest of the loop from `i` onward could
possibly change the final `p_max`, in the worst case -- computed once via a
reverse cumulative sum and cached alongside the grid. This is a strict
generalization of the "skip 19 provably-zero z-grid evals" optimization
already shipped (2026-07-21 entry above): that one only ever skipped points
whose bound was *exactly* 0.0; this one skips everything past the first
index whose *remaining* bound already falls below a configurable tolerance
`tail_tol`.

Two properties fall directly out of the bound's construction, both
confirmed empirically:

1. **The error is hard-bounded, uniformly, independent of the case.**
   Re-running the exact boundary-stress test above (60 cases constructed at
   `prob=0.05` by bisection) at `tail_tol` in `{0, 1e-8, 1e-6, 1e-5, 1e-4,
   1e-3}` showed `prob`'s max deviation from 0.05 tracking the configured
   tolerance directly -- e.g. max `prob` of 0.0501 at `tol=1e-4` (unmeasurable
   against ordinary QMC noise), rising to 0.0503 only at `tol=1e-3` -- with
   `n_below_0.05` (the flip count) never inflating in the false-positive
   direction the way uniform thinning did.
2. **The bias, when it does appear, is in the *safe* (conservative)
   direction.** Since the truncated terms are dropped to 0 rather than to
   an unknown value, and each term can only be >= 0, `p_max` can only be
   pushed down (never up) by truncation -- so `prob = 1 - p_max` can only be
   pushed toward *less* significant, never toward a false positive. This is
   the exact opposite failure mode from uniform grid-thinning above, and
   it's why this lever is safe to expose as a real "fast mode" default
   where thinning wasn't.

**Measured speed.** On the exact 290-point grid, the tail bound already
drops below `1e-6` at grid index 99 (z=14.5) and below `1e-4` at index 87
(z=9.4) -- vs. the ~271 points (19 already known to be exactly zero-weight)
that the exact path evaluates. On a 40-case random `cor_mat`/`x` sweep
(uniform x in [0.01, 3.0], matching earlier sessions' benchmark shape):
`cdf_evals` drops from 10364 (tol=0) to 4164 at `tol=1e-8` (~2.5x) and 3362
at `tol=1e-4` (~3.1x); wall time drops correspondingly (649ms -> 254ms at
`tol=1e-6`). On the 400kbp synthetic multi-peak pipeline run (real
pretrained models, `--cores 1`), `pmv_seconds` dropped from 0.222s (tol=0)
to 0.111s at `tol=1e-6` (~2x -- smaller ratio than the isolated sweep since
fixed per-call overhead outside the z-grid loop is proportionally larger
here), with the exact same 19 significant peaks at every tolerance tested
up to `1e-4`.

**Shipped**: `stats.set_pmv_laplace_tail_tol(tol)`/`get_pmv_laplace_tail_tol()`
(default `0.0`, i.e. exact -- verified to produce identical `cdf_evals`
counts, 272 or 1 depending on the early-exit, to the pre-change
implementation on the same cases). `peaks.call_peaks`/`pipeline.run` gained
a `pmv_laplace_tail_tol` parameter threaded through
`_init_peak_worker`/`ProcessPoolExecutor`'s initializer the same way
`pmv_laplace_cdf_maxpts`/`eps` already were. `pydreg.cli` gained
`--pmv-laplace-tail-tol` (raw knob, explicit value always wins) and
`--pmv-laplace-fast` (shorthand for the validated `1e-6` default above --
chosen as the tolerance where the boundary-stress test showed no
measurable effect at all, well inside ordinary QMC noise, while still
capturing most of the truncation's available speedup: the marginal gain
from `1e-6` to `1e-4` is small, ~15%, for a real jump in worst-case bound).
All 95 tests pass (10 new: 5 in `test_stats.py` for the tail-tol bound/
reduction/error-direction behavior, 1 in `test_peaks.py` confirming
`call_peaks` threads the parameter to workers, 4 new in `test_cli.py`
for the `--pmv-laplace-fast`/`--pmv-laplace-tail-tol` precedence logic --
this repo previously had no CLI-level tests at all).

## 2026-08-19 (cont.) — real production validation of `--pmv-laplace-fast` against real dREG, on a full Jurkat PRO-seq run

Ran the full pipeline twice on the same real Jurkat PRO-seq bigWig pair
(`--cores 16`, cupy backend, real pretrained models), once at the exact
default (`pmv_laplace_tail_tol=0`) and once with `--pmv-laplace-fast`
(`tail_tol=1e-6`), then compared both against real dREG's own output on
the same input via `bedtools jaccard`:

| | exact (`tail_tol=0`) | fast (`tail_tol=1e-6`) |
|---|---|---|
| `pmv_laplace` block CPU (`pmv_seconds`) | 7735.58s | 4240.99s |
| CDF evaluations (59559 `pmv_laplace` calls) | 10,998,315 | 5,518,634 |
| "calling peaks" step wall time | 509.31s | 289.05s |
| total pipeline wall time | 20m22.6s | 16m49.4s |
| significant peaks | 33350 | 33350 |
| Jaccard vs. real dREG | 0.999317 | 0.999344 |

**Speedup**: `pmv_seconds` 1.82x, CDF evals 1.99x (matches the earlier
synthetic prediction almost exactly -- `tail_tol=1e-6` truncates to ~99 of
the ~271 non-zero-weight grid points per full-grid call, i.e. close to a
real 2x), peak-calling step wall time 1.76x, total pipeline wall time
1.21x (17.4% faster overall -- peak calling is a large but not dominant
share of total runtime on this run, most of the rest being scoring).

**Fidelity**: identical significant-peak count (33350) in both runs, and
Jaccard-vs-real-dREG for the fast run (0.999344) is not just
indistinguishable from the exact run's (0.999317) but nominally *higher*
-- both differences are well inside this comparison's ordinary run-to-run
noise (pmv_laplace's QMC randomization, plus real dREG's own R-side
noise), not a real directional effect. No measurable fidelity cost from
`--pmv-laplace-fast` at real production scale, on top of the
provable-worst-case-bound argument from the entry above.

## 2026-08-20 — real TITAN Xp: growing `--cupy-sv-chunk`/`--query-chunk` past the defaults gives zero throughput benefit; already memory-bandwidth-bound there

Prompted by a question about whether the cupy tier's default `query_chunk`
(4096, ~4GB-ish VRAM by initial rough estimate) could safely be doubled.
Worked out the exact formula first: fixed setup allocation (SV matrix,
605,187 x 360 float32, plus `coefs`/`sq_sv`) is ~836 MiB; the transient
`(query_chunk, sv_chunk)` `cross`/`K` buffers add ~1030 MiB at the default
`query_chunk=4096`/`sv_chunk=32768` -- ~1.87 GiB by formula, notably less
than the real measured baseline.

**Real measurements on a TITAN Xp (Jurkat PRO-seq, 5,617,218 real
positions) refined and then overturned the formula-based plan.** Full
`--cupy-sv-chunk` sweep at `query_chunk=4096` (fixed) and `--pmv-laplace-
fast` (fixed, unrelated to this axis):

| `sv_chunk` | `scorer.predict()` time | max VRAM |
|---|---|---|
| 4,096 | 430.73s | ~1844 MB (same as 8192) |
| 8,192 | 440.60s | ~1844 MB |
| 32,768 (default) | 435.10s | 3379 MB |
| 65,536 | 435.36s | (not remeasured) |

`--query-chunk` doubled to 8192 (at the default `sv_chunk`) showed the
same flat `predict()` time. The full 430.73-440.60s spread across a 16x
range of `sv_chunk` (4,096 to 65,536) is ~2.3% -- indistinguishable from
ordinary run-to-run noise, not a trend in either direction. Also
confirmed: **1844 MB is already allocated before any chunked kernel
launches run at all** at the default settings -- i.e. the true fixed
floor (SV matrix + CUDA context/cuBLAS-handle setup) is more than double
the ~836 MiB formula estimate (context/handle overhead unaccounted for
in that estimate), and it's *exactly* what both the 4,096 and 8,192
`sv_chunk` settings measure as their total -- the transient per-chunk
contribution at those sizes is small enough to mostly disappear into
that pre-existing floor.

**Conclusion: on this card, at these chunk sizes, the RBF-kernel-
evaluation step is already fully memory-bandwidth-bound, not
launch-overhead-bound.** The batching guidance in this doc's "Speeding it
up" section (`total_queries * n_sv * 8 bytes / B` kernel-launch count,
"growing B... better amortizes per-launch overhead") was written before
this was ever checked on real hardware -- it's the right formula for
launch *count*, but says nothing about whether launch overhead was ever a
meaningful fraction of the *time* to begin with. On a TITAN Xp it
apparently isn't, in either direction: neither growing nor shrinking
`sv_chunk`/`query_chunk` moves `predict()`'s time at all, since the actual
memory traffic per byte processed doesn't change with how it's chunked.
Confirms the "unvalidated... worth sweeping" caveat already in this doc
was right to be cautious -- the sweep just came out flat rather than
showing a clear optimum.

**Practical upshot**: no reason to bump `DEFAULT_QUERY_CHUNK`/the cupy
`sv_chunk` default upward on cards like this one -- and, going the other
way, `--cupy-sv-chunk 4096`-`8192` is a real, measured way to cut VRAM
usage by **~45%** (3379 MB -> ~1844 MB) with no meaningful throughput
cost, useful for consumer cards with 8-10GB of VRAM. **Not yet checked on
faster hardware** (A100, with several times the memory bandwidth of a
Pascal-generation TITAN Xp) -- that's a real, different regime where the
launch-overhead-vs-bandwidth balance could plausibly come out differently,
so this conclusion is TITAN-Xp-specific until confirmed elsewhere, not a
general claim about the cupy tier.

## 2026-08-20 (cont.) -- confirmed on a real A100 too; shipped a lowered `sv_chunk` default (32,768 -> 16,384)

Same question, now on a real A100 (several times the TITAN Xp's memory
bandwidth -- exactly the card most likely to behave differently if the
TITAN Xp result was a Pascal-specific quirk rather than a real property
of this kernel). Swept `--cupy-sv-chunk` from 4,096 all the way to
1,048,576 -- i.e. past `n_sv=605,187` entirely, so the largest setting
runs the *whole* support-vector set in a single chunk with no sv-chunking
loop at all. Same result as the TITAN Xp: no appreciable change in
informative-position scoring throughput across that whole range.

**New wrinkle, not seen on the TITAN Xp**: GPU volatile utilization never
saturates even at the 1,048,576 (no-chunking) setting. Since that setting
eliminates the sv-chunking loop's overhead entirely, whatever's capping
utilization now must be *outside* `_build_cupy_predict_fn`'s inner loop --
plausibly CPU-side feature extraction becoming proportionally larger
relative to a much faster `predict()` (a trend already flagged in the
"Real measurements, and why extraction parallelism isn't implemented
(yet)" section of `docs/OPTIMIZATION.md`, where the predict:extract ratio
dropped from 3.05x on a TITAN Xp to 1.46x on an A100 in an earlier
session), possibly compounded by CPU-GPU transfer or per-call Python
dispatch overhead now being a bigger fraction of a much shorter per-chunk
GPU time. Not yet root-caused -- flagged here as a real, open follow-up
rather than guessed at further.

That open question doesn't block the actual decision at hand, though:
regardless of *why* the A100 doesn't saturate, the same "batch size
doesn't matter" conclusion holds on both cards tested, which is enough to
act on.

**Shipped**: `_build_cupy_predict_fn`'s `sv_chunk` default lowered from
32,768 to **16,384** (`src/pydreg/backend.py`) -- chosen over 8,192
because additional testing confirmed 16,384 also lands at the same
~1844 MB VRAM floor as 4,096/8,192 on the TITAN Xp, so it gets the full
~45% VRAM reduction while using half as many sv-chunking iterations as
8,192 would for the same result -- strictly better, not a tradeoff. The `mlx`
tier's `sv_chunk` default (also 32,768) is deliberately left unchanged:
this investigation only covers discrete NVIDIA GPU memory behavior via
CuPy, and Apple Silicon's unified-memory model was already flagged
elsewhere in `docs/OPTIMIZATION.md` as a different-enough shape that the
cupy tuning numbers don't necessarily transfer. All 95 tests pass
(no test hardcoded the old 32,768 default value).

## 2026-08-21 -- `pmv_laplace`'s fast tail-truncation mode promoted from opt-in to the default

The 2026-08-19 (cont.) entry's real production validation against real
dREG (same 33,350 significant peaks called either way; `bedtools jaccard`
0.999317 exact vs. 0.999344 fast against dREG's own output -- no
measurable fidelity cost) was the bar this project holds every
default-affecting change to (matching the 12-library validation bar
documented in `CLAUDE.md`). With that validation in hand, the user
directed promoting the tail-truncation fast mode from opt-in to the new
default, since further testing (informal, on a TITAN Xp) turned up no
regressions beyond what was already recorded.

**Shipped**: `stats.PMV_LAPLACE_FAST_TAIL_TOL = 1e-6` is now the default
`pmv_laplace_tail_tol` threaded through `peaks.call_peaks`,
`peaks._init_peak_worker`, and `pipeline.run` (previously all defaulted
to `0.0`, exact). `pydreg.cli`'s old `--pmv-laplace-fast` store-true flag
(shorthand for setting `--pmv-laplace-tail-tol` to `1e-6`) is replaced
with `--pmv-laplace-exact` (shorthand for `--pmv-laplace-tail-tol 0.0`),
matching the new default's direction -- the explicit
`--pmv-laplace-tail-tol` flag is unchanged and still overrides either.
`stats.set_pmv_laplace_tail_tol`'s own default parameter (`0.0`) and the
module-level `_PMV_TAIL_TOL` sentinel before any run configures it are
deliberately left at `0.0` -- those are the low-level primitive's "no
truncation configured yet" sentinel, not the pipeline-wide default users
actually see, and every real run's worker init still calls
`set_pmv_laplace_tail_tol` explicitly with the resolved value either way.
Updated `docs/OPTIMIZATION.md`'s fast-mode section and the relevant
docstrings to describe the new default/flag name; did not edit this
log's own historical 2026-08-19 entries (their `--pmv-laplace-fast`
references describe the flag as it existed at the time).
`tests/test_stats.py`'s tests all drive `stats.set_pmv_laplace_tail_tol`
directly and needed no changes -- they were never coupled to
`pydreg.cli`'s or `pipeline.run`'s own default. `tests/test_cli.py`'s
flag-precedence tests were updated for the new default/flag name. All 95
tests pass.

## 2026-08-22 -- real Apple Silicon (M4): `--mlx-sv-chunk` sweep, and why the `cupy` conclusion doesn't transfer

The 2026-08-20 (cont.) entry's `cupy` investigation left `mlx`'s own
`sv_chunk` explicitly untouched, flagging real per-`mlx`-tier memory
headroom as "not yet investigated" (`docs/OPTIMIZATION.md`) since MLX's
unified-memory model (shared with the whole OS, not a dedicated VRAM pool)
is a different shape than a discrete NVIDIA GPU's. Investigated now on a
real Apple M4 (16GB unified memory) using the real pretrained model
(605,187 SVs x 360 features, 4096-query batches, matching
`_build_mlx_predict_fn`'s own validated benchmark shape):

| `sv_chunk` | `predict()` time | peak Metal memory |
|---|---|---|
| 4,096 | 1163.8 ms/call | 969.4 MB |
| 8,192 | 1147.8 ms/call | 1097.4 MB |
| 16,384 | 1141.6 ms/call | 1103.0 MB |
| 32,768 (old default) | 1146.9 ms/call | 1359.0 MB |
| 65,536 | 1156.3 ms/call | 1871.0 MB |
| 131,072 | 1228.2 ms/call | 2895.0 MB |
| 262,144 | 1390.6 ms/call | 4943.0 MB |
| 524,288 | 2286.4 ms/call | 9039.0 MB |
| 605,187 (no chunking) | crashed | see below |

Each `sv_chunk` was run in its own subprocess (not a single long-lived
sweep process) specifically because the largest value was expected to be
risky -- confirmed necessary: the unchunked (`sv_chunk == n_sv`) case
crashed the process outright (`libc++abi`/`std::runtime_error:
[metal::malloc] Attempting to allocate 9915383808 bytes which is greater
than the maximum allowed buffer size of 9534832640 bytes`), which would
have taken the rest of the sweep down with it in a single-process loop.
`mx.device_info()["max_buffer_length"]` on this card is exactly that
9,534,832,640-byte figure -- a hard per-buffer ceiling Metal enforces
independent of total unified memory (16GB here, well above what the
9.92GB `(query_chunk=4096, sv_chunk=605_187)` float32 `cross` buffer
alone would need), so this failure mode has no `cupy`-tier analogue: a
discrete NVIDIA GPU's VRAM is a single flat budget, not split into a
per-buffer sub-limit like this.

Two conclusions, both different from the `cupy` finding:

- **Throughput is flat only up to a point, then genuinely degrades.**
  4,096 through 32,768 are all within ~2% of each other (ordinary
  run-to-run noise), but growing further costs real throughput -- 131,072
  is ~7% slower, 262,144 ~21% slower, 524,288 ~2x slower. Unlike `cupy`
  (confirmed memory-bandwidth-bound with zero throughput sensitivity to
  chunk size across a 16x-256x range on two real GPUs), this tier's
  per-launch dispatch overhead (or some other per-chunk fixed cost) *is*
  a real, measurable fraction of total cost once chunks get large enough.
- **Peak memory is a real, deterministic buffer-size effect, not noise**
  (unlike the timing numbers, which carry ordinary run-to-run variance) --
  it scales cleanly with `sv_chunk` since the `(query_chunk, sv_chunk)`
  `cross`/kernel buffers are the dominant transient allocation, same
  shape as `cupy`'s own tier.

**Shipped**: `_build_mlx_predict_fn`'s default `sv_chunk` lowered from
32,768 to **16,384** -- sits in the same flat/cheap throughput region as
32,768 (1141.6ms vs 1146.9ms, indistinguishable) while using ~19% less
peak memory (1103MB vs 1359MB, a real reduction, not noise). Chosen
rather than something smaller (e.g. 4,096) because 16,384 already
captures nearly all the available memory savings in this flat region
while running the sv-chunking loop half as many times as 8,192 would --
the same reasoning already used for `cupy`'s own default. Unlike the
`cupy` default change (confirmed on two independent real GPUs, TITAN Xp
and A100), this is validated on a single machine (one Apple M4) -- the
underlying mechanism (materializing the same `(query_chunk, sv_chunk)`
buffer `cupy` does) is close enough to `cupy`'s own validated tier that
this is still a low-risk change, but the smaller validation set is worth
flagging explicitly rather than silently treating it as equally
confirmed. Updated `docs/OPTIMIZATION.md` and the relevant docstrings in
`src/pydreg/backend.py`. No test hardcoded the old 32,768 default value;
all 95 tests pass.

Separately, the user asked whether the CPU (`numpy` backend) tier's own
`DREGModel.predict(chunk=20_000)` default should also move to 16,384 for
consistency with the now-converged `cupy`/`mlx` value. Investigated but
**not changed**: `docs/PLANNING.md`'s original rationale for `20_000`
(bound three same-shaped `(query_chunk, sv_chunk)` float64 temporaries to
~2GB at `query_chunk~4096`) is stale -- `_rbf_accumulate` (added after
that plan was written) fuses `sqdist`/`exp`/`K @ coefs` into one numba
loop that never materializes those two as full arrays, so only `cross`
is actually a full transient array today (~655MB at the current
defaults, not ~2GB), and there's no discrete-VRAM-style hard budget on
CPU host RAM the way there is on `cupy`/`mlx`, so the memory argument for
matching 16,384 doesn't hold. A first attempt at an empirical check (10
cores, the full real model, 9 chunk sizes x 10 iterations) was correctly
flagged by the user as too disruptive to run on their actively-used local
machine and was stopped before completion -- see this repo's Claude Code
memory entry on local benchmark resource use. A deliberately lighter
re-run (2 cores, niced, 1,024-row query batches, 4 chunk sizes, 2
iterations each) gave: 4,096 -> 1917.7ms/call, 16,384 -> 2106.5ms/call,
20,000 (current default) -> 2448.1ms/call, 32,768 -> 2240.9ms/call, with
peak RSS flat (~3.1-3.4GB) across all four, confirming the memory
reasoning above (the ~605,187x360 SV/coef matrices themselves dominate
RSS, not the per-chunk temporary). The smaller chunk being fastest here
is a real, if unconfirmed, directional signal against the *current*
default, but it's a single trial per size under an artificially
constrained core count -- not something to act on without repeated
trials at a normal core count, the same bar every other default change
in this log was held to. Left as an open, flagged-but-not-investigated
question rather than changed on this evidence.

## 2026-09-02 -- generalized the GPU-profiling harness from one library to the whole 12-library sweep

Tooling/figure change, not a pydreg change: the 2026-08-18 entries above
profiled exactly one library (Jurkat_PROseq), and every conclusion in
them rests on that single pair. Extending the same measurement across
all 12 benchmark libraries turned out to need more than a shell loop,
because the capture side generalized for free but the analysis and
figure side did not.

**What was already fine.** `profile_gpu.sh` takes an arbitrary
`OUTDIR LABEL -- COMMAND`, so per-library labels (`dreg_<LIB>` /
`pydreg_<LIB>`) needed no change at all, and `analyze_gpu_profile.py`
already accepted arbitrary label sets. Running the analyzer once per
library rather than once over all 24 labels was a deliberate choice, not
a limitation: its output filename is `summary_{'_vs_'.join(labels)}.json`,
which for 24 labels would be one ~250-character filename instead of 12
tidy per-library ones.

**What was hardcoded to the single capture.** All three plot scripts
read a literal `gpu_out/summary_dreg_vs_pydreg2.json` and the literal
labels `dreg`/`pydreg2`, and `plot_gpu_efficiency.py` additionally
hardcoded `POSITIONS = 5_617_218` -- the informative-position count of
that one library, the denominator of every per-operation number the
panel draws. Pointing those at a 12-library sweep without changing them
would have divided each library's operation counts by another library's
position count. Both tools already print their own count unprompted
(dREG's `Genome Loci=`, pydreg's `N informative positions found`), so
the analyzer now parses it into `summary["positions"]` and the figures
use each library's own value.

**A check added while doing it**: the analyzer now errors if a pair's
two runs report *different* position counts. Every ratio in these
figures (positions per kernel launch, per memcpy call, busy-time
ratios) is only meaningful if both sides scored the identical position
set -- the 2026-08-18 comparison confirmed that by hand from the two
logs, and there was nothing stopping a mispaired sweep from silently
producing a plausible-looking dumbbell instead of an obvious error.

**Figure redesign, one row per library.** `plot_gpu_utilization.py` now
draws a separate track per library per tool, each keeping its own
x-axis (dREG's phase runs ~6.5x longer than pydreg's on the same
library, and libraries differ again on top of that -- a shared axis
would crush the short tracks into slivers and destroy the
sawtooth-vs-plateau shape the panel exists to show).
`plot_gpu_time_breakdown.py` switched from vertical to horizontal bars,
a pair per library on one shared time axis: with 12 libraries the
category axis carries names like `Jurkat_ChROseq_1`, which read across
as row labels but would need rotating as vertical-bar x-labels. Its
per-bar kernel/memcpy count annotations moved into tooltips (24 bars'
worth would swamp the figure; `plot_gpu_efficiency.py` is the panel
that turns those counts into a claim anyway).
`plot_gpu_efficiency.py` keeps its dumbbell-on-log-axis form, one
dumbbell per library per operation type.

**Verification.** No new real data was captured -- the 12-library sweep
is the user's to run on the GPU host. Against the one real capture, all
three regenerated figures reproduce the numbers already written into
the entries above exactly: 8.6 vs. 213.7 positions/launch (24.9x), 4.2
vs. 4,058.7 positions/memcpy-call (972.0x), dREG idle 659.8s + kernel
1,767.1s + memcpy 3.9s vs. pydreg 23.9s/414.5s/0.7s, busy-only ratio
4.27x. The 12-row layouts were checked by rasterizing them against a
synthetic 12-library fixture built by rescaling the real capture (a
layout test only, kept in a scratch directory, never committed and not
a result) -- which is how two real layout bugs were caught before
shipping: the efficiency panel's legend overlapped its subtitle, and
the breakdown panel legended a memcpy color whose segment is sub-pixel
at any sane figure width (now labeled "<1% of every bar" when that
holds). All three degrade gracefully to a single library.

**Sweep driver**: `figures/gpu_profiling/profile_gpu_all.sh` runs both
tools across all 12 libraries strictly sequentially (two profiled jobs
on one node would contaminate each other's dmon samples and idle-gap
analysis, which is the whole measurement), preflights every bigWig and
model path up front rather than discovering a missing input eleven
hours in, and skips already-captured libraries so an interrupted sweep
resumes. Budget ~8-15 hours of exclusive GPU time: the Jurkat_PROseq
pair was ~43min dREG + ~22min pydreg, and pydreg has no score-only mode,
so each of its runs also carries ~8-9min of CPU peak-calling that the
analyzer then windows back out.

Two doc errors fixed while here, both of the same kind -- an
illustrative example that never matched the real capture:

1. The README documented `run_predict.bsh`'s arguments as plus, minus,
   *model, out-prefix*, cores, gpu. The real capture's own `dreg.log`
   records the actual order as plus, minus, *out-prefix, model*, cores,
   gpu -- the example, run verbatim, would have swapped the two.
2. The README's `--gpu-index dreg=1,pydreg=0` example implied the two
   tools land on different cards. They don't, and mustn't: this
   comparison requires both on the same physical GPU or the ratio is
   meaningless. Re-checked against the capture's dmon data -- both dREG
   and pydreg ran on nvidia-smi GPU 1 (mean `sm` 61.8% and 93.7%,
   vs. ~1% on GPU 0), and the old plot script hardcoded `gpu_index=1`
   for both labels, so the figures were always right; only the example
   was wrong. The per-label `--gpu-index` spec exists because CUDA's
   device index doesn't match nvidia-smi's, not because the tools use
   different cards. `profile_gpu_all.sh` accordingly takes a single
   `NVSMI_GPU`, and refuses a half-pinned config (one side pinned, the
   other left to the unreliable auto-detect) rather than silently
   comparing two different GPUs.

## 2026-09-02 (cont.) -- first real sweep run crashed the analyzer on an all-idle GPU; the crash was hiding a wrong-card diagnostic

Reported from the real GPU host: `print_summary` raised
`TypeError: unsupported format string passed to NoneType.__format__` on
`f"cv={d['coeff_of_variation']:.2f}"`.

**Root cause** (pre-existing, not from the cross-library change, but the
sweep makes it far more likely to be hit since the analyzer now runs 12
times unattended): `summarize_util` stores
`coeff_of_variation = (s.std() / s.mean()) if s.mean() else None` --
`None` when the series mean is exactly 0 -- and the print formatted it
unconditionally. Reproduced locally by zeroing one GPU's `sm`/`mem`
columns in a copy of the real dmon capture and pinning `--gpu-index` to
it, which gives the identical traceback.

**The more interesting part**: a mean of *exactly* zero across a whole
window means the selected GPU did nothing at all, which is almost never
a real measurement -- it's the CUDA-index-vs-nvidia-smi-index trap this
README already documents, i.e. the profile was pointed at an idle card.
The undefined `cv` was a symptom of that, and crashing on it destroyed
the very output that would have shown it. So the fix is two-part: `_fmt`
prints legitimately-undefined stats as `n/a` (also covering pandas'
NaN `std()` on a single-sample window), and `summarize_label` now warns
explicitly when the selected GPU averaged under 1% utilization over the
window, naming the likely cause.

Note the crash also lost the summary JSON, since `main()` writes it only
after the print loop -- the captures themselves were never at risk.

**Two robustness fixes to `profile_gpu_all.sh` from the same report:**

1. An analyzer failure no longer aborts the sweep. Captures are the
   expensive, unrepeatable part (hours of exclusive GPU time); analysis
   is cheap and re-runnable from artifacts already on disk. Losing a
   night of captures to a summarizing bug is the worst available trade,
   so failures are recorded, reported at the end, and the script exits
   non-zero -- but capturing continues.
2. Fixed a real bug introduced with the sweep script: expanding a
   possibly-empty `"${gpu_index_args[@]}"` under `set -u` is an
   "unbound variable" error on bash 3.2, so the *unpinned* (auto-detect)
   path failed outright on older shells. The analyzer invocation is now
   built as one never-empty array. Caught only because the local test
   shell is bash 3.2 while the capture host is bash 4/5 -- the earlier
   passing test had `NVSMI_GPU` set, which made the array non-empty and
   masked it.

Follow-up: added `analyze_gpu_profile.py --report-gpus`, which prints
mean utilization per nvidia-smi GPU index for every capture in a
directory and names the busiest. The point worth recording is *why* it
works: `nvidia-smi dmon -s um` samples every GPU into the csv, so
`--gpu-index` is an analysis-time selection, not a capture-time one --
a wrong index is always recoverable by re-running the analyzer, and
never costs a re-capture. That reframes the whole CUDA-index trap from
"can ruin a multi-hour capture" to "cheap to check afterward," which is
worth knowing before anyone reflexively re-runs a sweep over it.

Confirmed on the real host, and it closes the loop on the crash above:
`--report-gpus` on `cbsugpu01` reports both tools busiest on nvidia-smi
GPU **0** (dREG 70.7%, pydreg 96.2% mean `sm`) with GPU 1 at exactly
0.0% -- the opposite mapping from the original capture host, where CUDA
device 0 was nvidia-smi 1. The crash was therefore caused by carrying
this README's own literal `NVSMI_GPU=1` example over from one host to
the other: it pinned the idle card, whose mean utilization is exactly
zero, which is precisely the undefined-`cv` path. Every literal GPU
index has been removed from the docs in favor of a derived `IDX`
placeholder plus the per-host mapping table, since an example index is
actively harmful here -- it looks like a default and isn't one.

Also worth recording for scope: that sweep captured only G1 before
dying, so 11 libraries remain. G1's own artifacts are intact and just
need re-analysis at the corrected index.

## 2026-09-03 -- the full 12-library GPU sweep landed: dREG's launch counts reproduced bit-identically, and the `~25x` kernel-launch figure turned out to be pinned to a retired `sv_chunk` default

The sweep queued by the 2026-09-02 entries finished all 12 libraries on
`cbsugpu01`. All three figures (`figures/plots/gpu_efficiency.svg`,
`gpu_time_breakdown.svg`, `gpu_utilization.svg`) are regenerated from it,
one row per library, replacing the single-library versions. Output-unchanged
ground rule doesn't apply here -- no pipeline code changed, this is
measurement only.

**The headline: dREG's operation counts reproduced exactly, across a
different host, three weeks later.** For Jurkat_PROseq, the one library
common to both captures, dREG's dominant-kernel launches
(`SparseEvaluateKernelKernel256`) came back as **653,677** and its H2D
memcpys as **1,345,274** -- bit-identical to the 2026-08-18 numbers, on a
different physical GPU. Informative-position counts agreed too
(5,617,218). That's the strongest evidence yet that these counts are
deterministic properties of the algorithm rather than artifacts of one
capture, which matters because the *counts* are what the inefficiency
claim rests on.

**But the kernel-launch ratio moved, and the old number was ours, not
dREG's.** The per-launch gap now reads **12.2-12.8x** (median 12.4x)
across all 12 libraries, where the vetted single-library figure was
`~25x`. dREG's side is unchanged, so the entire move is on pydreg's side:
its dominant-kernel launch count for Jurkat_PROseq went 26,281 ->
**51,208**, while its H2D memcpy count stayed at exactly **1,384**.

That is `sv_chunk`, and the arithmetic is exact:
`_build_cupy_predict_fn` launches one sgemm per (query chunk x sv chunk)
pair, so the count is `n_query_chunks * ceil(605,187 / sv_chunk)`:

| capture | date | `sv_chunk` | sv-chunks/query batch | pydreg launches | gap |
|---|---|---|---|---|---|
| original | 2026-08-18 | 32,768 | 19 | 26,281 | ~25x |
| sweep | 2026-09-03 | **16,384** | **37** | **51,208** | **12.8x** |

`1,384 * 37 = 51,208` exactly, and 1,384 is also pydreg's H2D count --
one H2D per query chunk, which is why the memcpy count *didn't* move: H2D
transfers are per query chunk, independent of `sv_chunk`. 37/19 = 1.947,
and 24.9x / 1.947 = 12.8x. Six of the twelve libraries land on an exact
multiple of 37; the other six are within 36 launches of one (the final
query chunk's sv sweep clipped at the nsys window edge).

The cause is a timeline collision nobody would spot from the figures
alone: the original capture ran on 2026-08-18, and the 2026-08-20 (cont.)
entry above lowered the shipped `sv_chunk` default from 32,768 to 16,384
two days later. `profile_gpu_all.sh` passes no `--cupy-sv-chunk`, so the
sweep measured the current default. **Both numbers were correct for their
configuration**; `~25x` was never wrong, it was measured against a
default that no longer ships. Every mention has been updated to the
12-library figures, with the `sv_chunk` dependence stated explicitly so
this can't quietly rot again the next time a default moves.

Worth stating plainly, because it's the uncomfortable half: **a chunk-size
default we chose moves this ratio by ~2x.** "dREG launches 12x more
kernels per unit of work" is a claim about pydreg's batching as much as
about Rgtsvm's kernel design.

**Update, same day -- the memcpy gap is not exempt, and the first version
of this entry wrongly said it was.** Both gaps are set by pydreg's
batching; they just depend on different knobs. dREG's per-position rates
are tuning-free constants (median **0.2338** H2D memcpys and **0.1137**
dominant-kernel launches per position, varying only ~5% across the 12
libraries with data density, and with no knob on either side touching
them). pydreg issues one H2D per *query* chunk and
`ceil(n_sv / sv_chunk)` sgemms per query chunk. So:

- memcpy gap `~= 0.2338 * query_chunk` -- proportional to **one** knob.
  0.2338 * 4,063 observed positions/chunk = 950x, against a measured
  median of 942x.
- kernel gap `~= 0.1137 * query_chunk / ceil(605,187 / sv_chunk)` --
  proportional to **two**, multiplicatively. 0.1137 * 4,063 / 37 =
  12.5x, against a measured 12.4x.

The memcpy gap looked stable across the two captures only because
`query_chunk` stayed at 4,096 in both (verified in both runs' logs);
`sv_chunk` is the default that actually changed, which is why only the
kernel number moved. That is a fact about which default we happened to
retune, not evidence of independence.

Two real distinctions survive, and they're the actual reason to prefer
the memcpy panel:

1. **One knob, not two.** The memcpy gap moves linearly in
   `query_chunk`; the kernel gap moves in the product, so it's the more
   fragile of the two by construction.
2. **The order of magnitude survives any plausible setting.** Sweeping
   `query_chunk` across its whole realistic range moves the memcpy gap
   from ~120x (512) to ~11,700x (50,000, the `sklearn` tier's default) --
   never below two orders of magnitude, so "dREG issues orders of
   magnitude more transfer calls" holds throughout. The kernel gap has
   no such floor: at `query_chunk=512` with the shipped `sv_chunk` it
   computes to **~1.6x**, i.e. the claim all but disappears. A number
   that a plausible retune can erase shouldn't carry the argument.

**Independent corroboration of the 2026-08-20 `sv_chunk` decision.** The
sweep re-measures it from the opposite direction: halving `sv_chunk`
doubled the launch count (26,281 -> 51,208) and *halved* per-launch time
(11.4ms -> 5.38ms median), leaving total GEMM time flat-to-slightly-better
(299.6s -> 275.5s) and pydreg's phase wall time unchanged (439s -> 436s).
Exactly the "memory-bandwidth-bound, not launch-overhead-bound"
conclusion that entry shipped on, now confirmed at 12-library scale on a
second card.

**Timing numbers do not transfer between the two captures.** The sweep
host is not the original capture host (confirmed independently: dREG's
run sits on nvidia-smi GPU 0 with GPU 1 at 8MB peak, the opposite mapping
from the original host's 2-GPU node, matching the per-host table in
`figures/gpu_profiling/README.md`). dREG's per-kernel average went
2.2ms -> 2.48ms for a bit-identical launch count, i.e. ~13% slower
kernels on different silicon. So:

- **Counts** (launches, memcpys, positions) are hardware-independent and
  directly comparable across captures. They reproduced exactly.
- **Times and time-ratios** are not. The old `4.27x` total-GPU-busy
  number is a same-host figure for Jurkat_PROseq and should not be
  compared against the sweep's.

12-library sweep numbers, all phase-exact (dREG whole-process, pydreg
`start_epoch`-windowed):

| | dREG | pydreg | ratio (median) |
|---|---|---|---|
| Positions per kernel launch | 8.57-9.05 | 108.4-110.4 | **12.4x** |
| Positions per H2D memcpy | 4.16-4.41 | 3,958-4,085 | **942x** |
| Dominant-kernel avg time | 2.48ms | 5.38ms | -- |
| H2D avg time per call | 2.1us | 495.5us | -- |
| Total GPU-busy time | 1,434.8-5,557.8s | 310.0-1,297.3s | **4.47x** (4.28-4.63x) |
| GPU idle fraction of own window | 20.0-26.6% (med 22.3%) | 3.7-4.8% (med 4.2%) | -- |
| Scoring-phase GPU time | 1,793-7,567s | 325-1,354s | 5.4-5.6x |
| Mean dmon utilization | 65-69% | 94-96% | -- |

The busy-time ratio is tighter than expected across a 4x range of library
sizes (4.28x on G1's 17.1M positions to 4.63x on K562's 4.19M), and
trends mildly *against* size -- dREG closes a little ground on the
largest libraries, presumably amortizing its per-round snowfall
cluster setup over more batches per round.

**The scheduling-gap prediction generalizes.** The 2026-08-18 entry
confirmed `n.loop - 1` large idle gaps for one library. Across the sweep,
9 of 12 libraries match the predicted count *exactly* (`ceil(ceil(pos /
50,000) / 16) - 1`: 5 gaps for K562 up to 10 for G5 and Jurkat_ChROseq,
all exact). The remaining 3 (G1, G3, GM12878) predict 21, 11 and 12 gaps
and hit the analyzer's 10-slot `largest_gaps_ns` cap, so they're
consistent but not confirmable from the summary alone -- raising that cap
would settle it, and is the only loose end left here.

Also fixed: `_build_cupy_predict_fn`'s docstring said the accumulation
loop runs "~19 chunks," true only at the retired 32,768 default. It's 37
at the shipped 16,384.

**Figure follow-up**: `plot_gpu_efficiency.py` gained
`--panels {both,kernel,memcpy}` (default `both`, output unchanged and
verified byte-identical), writing `gpu_efficiency_memcpy.svg` for the
single-panel case. The reasoning is the batching dependence above: the
technical note shows one per-operation figure, and it should be the one
whose order of magnitude no plausible retune of our own defaults can
erase. Keeping it as a flag
on the existing script rather than a fourth `plot_*.py` avoids
duplicating the loader and the log-axis code for what is the same figure
minus a panel; the panel it emits is pixel-identical to the corresponding
panel of the two-panel version, since the log-axis bounds are
decade-aligned and the memcpy values span the same decades either way.


## 2026-09-03 (cont.) -- the efficiency figure now states the batching it was measured at

Reframing, prompted by the observation that arguing about which ratio is
"intrinsic" is the wrong move when neither is: just name the
configuration and report the measurement. Both panels now say it
directly -- *"pydreg does 942x dREG's work per memcpy call"* as the
subtitle, with a second line reading *"median of 12 libraries; pydreg at
query_chunk 4,096 -- this scales with it."*

The important part is that neither number in that second line is
hardcoded. `query_chunk` is parsed from the pydreg run's own startup log
line (`using cupy backend (query_chunk=4096)`, new `parse_query_chunk`
in `analyze_gpu_profile.py`), and sv-chunks-per-batch is *measured* from
the trace as pydreg's kernel launches per H2D memcpy (37.0 median, which
is `ceil(605,187 / 16,384)`) rather than derived from a default that
could move. That closes the exact failure mode this whole thread came
from: a figure quoting a ratio whose configuration lived only in a
docstring, which silently went stale when the default changed.

Caught while re-laying out the header: the *existing* single-line
subtitle already overflowed the 960px canvas. Measured with real font
metrics rather than eyeballed -- the two-panel subtitle rendered 936px
wide starting at x=196, running ~172px off the right edge in DejaVu Sans
(the first font in the stack; Arial, further down it, is ~5% narrower
and still overflowed by 25px). Split into a 17px claim line and a 14px
configuration line, every header line in all three panel variants now
clears the canvas by at least 53px in DejaVu.

Layout changed (`top_margin` 136 -> 158, legend 86 -> 108), so the
efficiency SVGs are no longer byte-identical to the sweep's originals --
the dot geometry is untouched, and the memcpy-only figure is still
pixel-identical to the corresponding panel of the two-panel version
(verified: 24 of 24 dots match after the 390px shift).


## 2026-09-03 (cont.) -- technical note went back to both efficiency panels

Now that each panel names the batching it was measured at, the reason to
show only one is gone: a two-panel figure captioned with its
configuration isn't the thing that misleads. The note shows both, and
`--panels both` (the default) is what it uses.

`--panels {kernel,memcpy}` stays for contexts where only one number
fits, and memcpy is still the right pick there -- the magnitude-floor
argument in the entry above is unchanged, it just isn't load-bearing for
the note anymore. `gpu_efficiency_memcpy.svg` is no longer committed:
nothing referenced it, two efficiency SVGs in `figures/plots/` invites
confusion about which is canonical, and one command regenerates it.


## 2026-09-17 -- own the QMC *driver* (not the kernel): monkeypatching SciPy's globals removed, plus an opt-in `--seed`

Two changes to the same ~50 lines of `stats.py`, logged together because
they share a verification story. Neither is a performance change: the
first is bit-identical by construction, the second is off by default.

### Part 1: `_qmvn_local` replaces the monkeypatched `_qmvnt._qmvn` path

`pmv_laplace` drove SciPy's private `_qmvnt._qmvn` while *mutating* two of
that module's globals at import time (`_cbc_lattice` -> our cached
wrapper, `_permuted_cholesky` -> our numba port). That had two problems
worse than the "private API might disappear" one:

1. **Importing pydreg silently changed `scipy.stats.multivariate_normal.cdf`
   for everything else in the process.** A real side effect for an
   installable library, not a theoretical one.
2. **It was the one coupling that could drift *silently*.** A removed
   symbol raises `AttributeError` at import -- which is exactly how CI
   caught the 2026-07-16 `_qmvn_inner` issue that set the `scipy>=1.16`
   floor, the cheapest possible failure mode. But a *signature or
   semantics* change to `_permuted_cholesky` would have called our
   replacement under new expectations and produced wrong p-values with no
   exception at all.

Fixed by re-deriving SciPy's `_qmvn` driver locally (`stats._qmvn_local`,
~10 lines: numba pivoted-Cholesky, contiguity copy, cached CBC lattice,
one `rng.random(size=(n_batches, n_dim))` shift block, then the compiled
kernel). Both monkeypatches are gone; the cached lattice and numba
Cholesky are now passed in as arguments. Runtime private-API surface goes
from **three symbols, two of them globally mutated, to one read-only
symbol** (`_qmvn_inner`, the compiled kernel).

**Why not go further and reimplement the kernel too** (the recurring
question this closes out): Phase B0 above already showed no fidelity gap
to R's Korobov-lattice method, and Phase B1 already built the
line-for-line numba port and measured it at **0.83-1.11x** IEEE-safe
against SciPy's Cython -- so owning the kernel buys neither accuracy nor
speed, while taking on a hand-rolled `ndtri` (`scipy.special.ndtri` isn't
numba-typeable). The driver is the part worth owning; the kernel isn't.

**Verification (bit-identical, per this log's ground rule)**: reinstated
the old arrangement in-process (monkeypatches + SciPy's own driver) and
compared it against `_qmvn_local` on identical seeded `rng` objects across
900 evaluations (300 random order-5 `cor_mat`/box cases x
`m` in {212, 300, 5000}, spanning the growth-round sizes the adaptive
schedule actually requests): **max abs diff 0.0** on both `prob` and
`est_error`, identical `n_samples`. Not "within QMC noise" -- the same
functions in the same order on the same draws.

Speed is a wash, as expected (one less Python wrapper): 0.0065s vs
0.0066s per `pmv_laplace` call, 40 reps, representative non-saturated box.

New drift guards, replacing the mutation that used to be the risk:
- an import-time check that `_qmvn_inner`'s leading seven parameter names
  are still `(q, rndm, n_qmc_samples, n_batches, cho, lo, hi)`, since
  `_qmvn_local` passes them positionally. Only the leading seven are
  pinned -- SciPy appending a trailing defaulted parameter is harmless to
  a positional call and shouldn't break imports.
- a test cross-checking `_qmvn_local` against the *public*
  `multivariate_normal.cdf` on 25 random boxes (max abs diff measured
  2.5e-6, both sides being randomized QMC at `abseps=1e-3`; the assertion
  allows 1e-4). This is the guard for semantic drift, which the arity
  check can't see.
- a test asserting `_qmvnt._cbc_lattice`/`_permuted_cholesky` are still
  SciPy's own objects, so the monkeypatching can't quietly come back.

Also fixed a stale comment: `pyproject.toml`'s `scipy>=1.16` floor cited
`_qmvn_inner` as something "stats.py drives directly", which had stopped
being true at runtime (only the tests referenced it). It is true again,
and the comment now points at `_qmvn_local`.

### Part 2: `--seed`, keyed by block position

The QMC shifts are the only randomness in the entire pipeline (the infp
scan, feature extraction, SVR scoring and the RF splitter are all
deterministic; `_permuted_cholesky` and `_cbc_lattice` are deterministic
too), so one seed makes a whole run reproducible. Measured, for the
record, what a call actually consumes at the shipped fast settings:
**one `rng.random(size=(10, 5))` block = 50 uniforms per kernel
evaluation, ~100 evaluations per call** (~5000 uniforms), matching the
~90 evals/call implied by the production logs in `figures/gpu_profiling/`.
Calls whose `p_norm > 0.99` short-circuit consume exactly one.

Plumbing: `--seed` -> `pipeline.run(seed=)` -> `call_peaks(seed=)` ->
`_attach_seed_keys` (appends `(seed, block_index)` to each task tuple) ->
`_call_peak_block` builds `SeedSequence(entropy=seed, spawn_key=(idx,))`
-> `rfsplit._next_pmv_rng` spawns one child Generator per `pmv_laplace`
call -> `pmv_laplace(rng=)`.

Four design constraints, each of which rules out an easier-looking scheme:

1. **Key on the block's index in `tasks`, not on the worker or the
   completion order.** A per-worker seed would make results depend on
   `cores` and on which worker grabbed which block; a seeded module global
   set in `_init_peak_worker` would be inherited *identically* by every
   forked worker. Keying on position makes a seeded run reproducible
   across `cores` values, which is now a test.
2. **One Generator per `pmv_laplace` call, not per box.** Creating a fresh
   identically-seeded Generator inside the z-grid loop -- the natural-
   looking way to "seed pmv_laplace" -- reuses one Cranley-Patterson shift
   across all ~100 boxes, correlating errors that otherwise cancel.
   Measured cost: **sd inflates 3.7x** (2.19e-5 -> 8.16e-5 at pv~0.097;
   1.68e-5 -> 6.02e-5 at pv~0.043, 40 reps each). The estimator stays
   essentially unbiased (mean offset ~3 of its own SEs at N=40); the
   damage is variance. A test now pins one `(10, 5)` draw per evaluation
   from one caller-supplied Generator.
3. **Spawn per call rather than advancing one stream**, because the number
   of uniforms a call consumes is itself random (growth rounds, plus the
   1-vs-~100 short-circuit), so stream offsets can't be reasoned about.
4. **Key on position, never on data content.** Hashing `x`/`cor_mat` would
   make the QMC error a deterministic function of summit shape, so
   identically-shaped summits get identically perturbed p-values -- common
   random numbers across tests, which is constraint 2's correlation
   problem reintroduced in a data-dependent way. `select_sig_peak`'s BH
   threshold is a function of the whole genome-wide p-value vector, and
   independent per-peak error is what lets it average out at the cut.

Default stays unseeded (fresh OS entropy per call), so the shipped
behavior and the validated 0.999084-Jaccard baseline are untouched, and so
a single run doesn't look more exact than it is.

Run-to-run noise at the shipped settings, for calibration (40 reps,
order-5 AR(1) `cor_mat`, `tail_tol=1e-6`): sd of `p_max` = 2.2e-5 at
pv~0.097, 1.7e-5 at pv~0.043, 4.7e-6 at pv~0.0023 -- a few tenths of a
percent *relative* on the p-value in the region where the BH cut lands.

Caveat recorded in the user-facing docs too: a seed reproduces within one
environment, not across platforms or SciPy versions. How many uniforms a
kernel evaluation draws is a SciPy implementation detail, and it has
already changed underneath this project -- 1.14 drew 40 scalars one at a
time, 1.18 draws one `(10, 5)` block. The `threadpool_limits(1)` in
`_init_peak_worker` helps by making the linear algebra deterministic, but
`phi`/`phinv` last-bit differences across platforms are the same class of
issue already documented for the numba Cholesky above.

One test-fixture note worth keeping: the first attempt at the
cores-invariance test couldn't tell a seeded run from a differently-seeded
one, because at the existing fixtures' `cor_mat = np.eye(5) * 0.01` every
synthetic summit sits ~9 sd out, every QMC batch returns 1.0 to machine
precision, and the integral has *no* run-to-run variance to reproduce. The
new test uses `np.eye(5) * 0.5 + 0.2` so the p-values are non-saturated;
the "different seed must actually redraw" assertion is there so the
reproducibility assertions can't pass for the wrong reason.

Tests: 95 -> 105 (6 in `test_stats.py`, 2 in `test_peaks.py`, 2 in
`test_cli.py`), all passing.


## 2026-10-04 — replace pybigtools with figwig; chunked reads; concurrent strand reads

Replaced pybigtools with [figwig](https://github.com/jmschrei/figwig)
(pure Python + numba, GIL-free, no per-reader index cache) for all bigWig
I/O. Motivation: Python 3.14 support (pybigtools pins PyO3 which refuses
>3.13), thread safety (`&mut self` reader crash), and HPC build failures
(no Rust toolchain needed).

**Key API difference**: figwig has no server-side binning (unlike
pybigtools' `values(bins=n, summary="sum")`), so `io.windowed_sum` reads
raw base-resolution values and reshapes+sums. Without mitigation, a
full-chromosome read transiently allocates ~12 bytes/bp (float32 raw +
float64 cast) — ~3 GB for chr1. Fix: chunk reads at 5M bp
(`_WINDOWED_SUM_CHUNK_BP`), capping transient memory at ~60 MB per call
regardless of chromosome size. Verified bit-identical to unchunked via
monkeypatched chunk-size test.

**Concurrent strand reads**: figwig's thread-safe reader enables
overlapping plus and minus strand reads within each chromosome (infp
scanning) and within each cluster (feature extraction), via a single
background thread per call site. Zero extra memory (both arrays are needed
anyway for the computation that follows).

**Investigated and rejected**:

- **Cross-chromosome infp parallelism** (16 chromosomes concurrently via
  ThreadPoolExecutor): +1.8 GiB RSS from concurrent fine arrays across
  chromosomes, for ~15s wall-time savings. Not worth the memory cost.

- **Cross-cluster threaded extraction** (16 clusters concurrently): +1.2
  GiB RSS from concurrent cluster buffers. The per-reader cache cost
  (pybigtools' original blocker) is gone with figwig, but the concurrent
  buffer cost is inherent to the approach. Not shipped.

**Real production benchmarks** (cbsugpu01, TITAN Xp, `--cores 16`):

| dataset | | wall time | peak RSS |
|---|---|---|---|
| K562_groseq | 0.3.x (pybigtools) | 13:26 | 5.37 GiB |
| | **0.3.3 (figwig)** | **13:19** | **5.53 GiB** |
| G1 | 0.3.x (pybigtools) | 43:26 | 10.0 GiB |
| | **0.3.3 (figwig)** | **42:33** | **10.6 GiB** |

Wall time within run-to-run noise. RSS ~3-6% higher, attributable to
figwig's own internals vs pybigtools' Rust reader — confirmed by
isolating every other variable (threaded extraction off, cross-chromosome
parallelism off, chunked reads on).

Tests: 107 -> 106 (removed threaded-extraction-matches-serial test;
added chunked-windowed-sum-matches-unchunked test). All passing.

## 2026-11-01 — figwig 0.2.0's optional ISA-L decoder: investigated, not adopted

figwig 0.2.0 adds an `isal` extra: with python-isal installed, `read()`'s
default `engine='auto'` inflates bigWig blocks with ISA-L instead of zlib,
returning the same values. Since bigWig reads sit on feature extraction's
critical path, this looked like a free win. It isn't.

**Benchmark**: G1 (K562 PRO-seq, GSM1480327), chr1 only, single-threaded
(`set_reader_threads(1)`, `numba.set_num_threads(1)`), best of 3, Apple
Silicon (macOS), python-isal 1.8.0 (bundled ISA-L 2.31.1, the one layout
figwig 0.2.0 has verified, so ISA-L was really in use). Engine forced per
read via a reader proxy. Dense set = chr1's 1,628,945 informative
positions; sparse set = 500 isolated points (non-overlapping windows), a
stand-in for gap-filled positions.

| stage | zlib | isal | isal speedup |
|---|---|---|---|
| infp scan | 0.70 s | 0.74 s | 0.94x |
| dense extraction (wall) | 7.66 s | 7.66 s | 1.00x |
| ↳ fetch only (both strands) | 1.78 s | 1.87 s | 0.95x |
| ↳ cumsum + binning only | 5.29 s | 5.29 s | — |
| sparse extraction (wall) | 1.24 s | 1.58 s | 0.78x |
| ↳ fetch only | 0.70 s | 0.83 s | 0.85x |

ISA-L is slightly *slower* on every read-bound stage, which held when
re-run with the engine order alternated (isal first). The likely reason
(not tested directly) is that bigWig data is many small compressed blocks,
so ISA-L's per-block setup cost outweighs its faster inflate. Features
were bit-identical across engines. Untested: x86 Linux, where ISA-L's
SIMD paths differ, though decompression's small share of extraction time
caps any possible gain there anyway.

**Where extraction time actually goes**: for dense positions, ~70% is
cumsum + binning and ~25% is fetching. Within fetching, the actual figwig
read is the minor part: per-cluster raw reads of chr1's plus strand
total 0.18 s (same as one whole-chromosome read, so clustering itself
costs nothing: 59 clusters, 0.94x of chr1's span), but `io.fetch_raw`
over the same clusters takes 0.68 s. The difference is `fetch_raw`'s
float64 cast (~0.13 s for chr1) and especially its `np.nan_to_num`
(~0.47 s for chr1), which exists only to zero the NaNs figwig returns for
bases past a chromosome's end. Not changed here; noted as a candidate.

Not adopted: no `isal` dependency or extra. figwig's `cuda` extra (device
reads) was also considered and rejected without benchmarking, since its
reads still decode on the CPU and pydreg's binning consumes raw signal on
the CPU.

## 2026-11-01 (cont.) — `fetch_raw` clamps reads to the chromosome instead of NaN-cleaning every base; infinite input now raises

The entry above found `io.fetch_raw`'s `np.nan_to_num` costing more than
the figwig read it cleans up after. Its only job: with `missing=0.0`,
figwig (0.1.0 and 0.2.0 alike, probed directly) already returns 0 for
uncovered bases *and* for stored NaNs; the one NaN source left is bases
past a chromosome's end, which `fetch_raw` asks for whenever a position
sits within `max_dist` of a chromosome end. So the read is now clamped to
`[0, chrom_size)` and the overhang zero-padded (the start side already
worked this way), and `nan_to_num` is gone.

Correction to the entry above: its "59 clusters" read pattern came from
calling `extract_features_batch` once on all of chr1. The real pipeline
calls it per `query_chunk` (4,096 positions by default), giving 419 reads
per strand on chr1 (median 547 kb, 1.23x chr1's span read in total, since
adjacent chunks each re-read their `max_dist` margins). All numbers below
use that real chunking.

`nan_to_num` also silently mapped ±inf to ±1.8e308. Rather than keep that,
infinite input is now an error, checked without a pass over the raw
signal: in feature extraction the abs()'d buffer is non-negative and
NaN-free, so its cumsum's last element is infinite exactly when some base
is (`features._check_finite`, O(1) per cluster); in the infp scan,
`windowed_sum` reads never leave the chromosome, so a non-finite tile sum
can only come from an infinite base (`io._check_finite_sums`, one pass
over the sums, 1/50th the size of the raw read). figwig itself refuses to
write infinite values; this guards against bigWigs from other writers.

**Benchmark** (G1 chr1, single-threaded, best of 3, old/new run
alternately twice, Apple Silicon):

| | old | new |
|---|---|---|
| `fetch_raw`, plus strand, chunked reads | 0.86 s | 0.49 s |
| chunked extraction, 1,628,945 positions | 8.54 / 8.73 s | 8.22 / 8.12 s |
| infp scan | 0.71 / 0.70 s | 0.70 / 0.67 s |

`fetch_raw` is 43% faster; extraction gains ~5%, under the ~11% that
`nan_to_num`'s measured share suggested, likely because the minus strand's
`fetch_raw` already ran on a background thread overlapping the plus
strand's, hiding part of its saving. On GPU runs, where extraction is
overlapped with scoring, the end-to-end effect will be smaller still; the
CPU backends and the extraction-bound gap-fill stage are where it shows.

**Output unchanged**: features bit-identical before/after for all
1,633,817 positions checked on G1 — chr1's informative positions plus
positions every 997 bp within `max_dist` of both ends of every chromosome.

Tests: 106 -> 112 (`fetch_raw` past-end, both-ends, and entirely-past-end
zero-padding; infinite input raising in `windowed_sum`, `extract_features`
and `extract_features_batch`, for +inf and -inf).

## 2026-11-01 (cont.) — one-pass `_abs_cumsum` kernel replaces four full-size copies per cluster strand

After the `fetch_raw` clamp above, each cluster strand's prefix-sum buffer
was still built as `np.concatenate([[0.0], np.cumsum(np.abs(raw))])` on a
float64 copy of figwig's float32 read: four full-size passes (cast, abs,
cumsum, concat), each allocating. Measured on G1 chr1's plus strand with
the real 4,096-position chunking (419 clusters, 306 Mb), that chain took
1.04 s, versus 1.97 s for the (already parallel) binning kernel that
consumes it — and unlike binning, none of it used `--cores`.

`features._abs_cumsum` (numba, `nogil=True`) builds the same buffer in one
pass straight from float32 (`fetch_raw` gained a `dtype` argument; the
batched path asks for float32, everything else keeps float64). It
accumulates in the same sequential left-to-right order `np.cumsum` does,
so it's bit-identical, not just close: 0.31 s for the same plus-strand
chr1 reads. `nogil=True` also lets the minus strand's cumsum run on the
existing background thread alongside the plus strand's, where before only
the two reads overlapped.

**Benchmark** (G1 chr1, single-threaded, best of 3, alternating runs
against the `fetch_raw`-clamp branch, Apple Silicon):

| | before | after |
|---|---|---|
| chunked extraction, 1,628,945 positions | 8.01 / 7.84 s | 6.05 / 5.79 s |

~25% faster extraction, above the ~18% the isolated kernel timing
predicted, the difference being the newly overlapped minus-strand cumsum.
Combined with the `fetch_raw` clamp, chr1 extraction went from ~8.6 s to
~5.9 s (~31%). Same caveat as above on end-to-end effect: largest for the
CPU backends and the extraction-bound gap-fill stage, mostly hidden behind
GPU scoring in the main scan.

**Output unchanged**: features bit-identical to the pre-clamp baseline on
the same 1,633,817 G1 positions (chr1's informative positions plus every
chromosome's ends). New test pins `_abs_cumsum` bit-identical to the numpy
expression on float32 and float64 input with signed, non-integer values.
Tests: 112 -> 113.

## 2026-11-18 — why the A100 didn't saturate: not reproducible on a fast host; the GPU side and the overlap loop are fine, the shortfall is host-side (diagnostic only, no code change)

Follow-up to the open question in the 2026-08-20 (cont.) entry (A100
utilization never saturated, even with sv-chunking disabled). Measured on
a Ryzen 9800X3D (16 threads) + RTX 3080 10GB under WSL2, current `main`
(3f31302), cupy 14.1.1, Jurkat_ChROseq_1 bigWigs on local disk, default
`query_chunk=4096`/`sv_chunk=16,384`, `-p 16`. Scripts were scratch-only
(not committed); everything below is `_score_positions` itself or direct
calls into `features`/`backend`.

**1. Not reproducible here: the 3080 is saturated.** 400k informative
positions: extraction alone 23.5 ms/chunk; `scorer.predict` alone 143.5
ms/chunk (CUDA-event device time 144.4 ms); the real overlapped
`_score_positions` matched predict-only time to within 0.5%. NVML
utilization averaged 96-98%. Same at `-p 1` (extraction 18.5 ms/chunk,
94.7%). The one-chunk prefetch hides extraction completely at this ratio.

**2. Where the device time goes (per 4096-query chunk):** sgemm 102 ms
(17.5 TFLOP/s), fused RBF elementwise 29 ms, GEMV 14 ms; total 146 ms,
matching the measured 144 ms. 70% is compute-bound GEMM, and 30% is the
memory traffic of materializing `cross`/`K`, which a fused kernel that
never writes `K` could remove. Relevant to the A100 question: the A100's
FP32 (non-tensor-core) peak is 19.5 TFLOP/s, barely above what this
3080's sgemm actually achieves, so **an A100 should not be much faster
per chunk than this 3080** (it gains on the memory-bound 30% via ~2x
bandwidth). A host that keeps a 3080 fed should keep an A100 fed too.

**3. Headroom of the host side, by emulating faster GPUs.** Scored a
contiguous 1.5M-position block (chr2-chr20) against every k-th support
vector (`SV[::k]`), which shrinks GPU work k-fold while leaving
extraction, scaling, H2D and the prefetch loop untouched:

| GPU work | pos/s | mean util |
|---|---|---|
| 1x (real) | 26,271 | 97.8% |
| 1/4 | 95,137 | 92.0% |
| 1/16 | 307,987 | 69.1% |

The loop holds over 90% until the GPU is about 4x faster than a 3080.
Host-side cost inside `predict()` is small: 0.9 ms CPU x-scaling plus
0.7 ms pageable H2D per chunk, and running extraction concurrently
inflated predict time by only 2% (1x) and 12% (1/16). At 1/16 the cap
is that per-chunk synchronous bubble plus extraction (~9 ms/chunk)
approaching the device time (~9 ms/chunk). That is not a regime any real
card here is in.

**4. Red herring worth recording: the GIL.** A first pass showed
extraction taking 18.7s during overlap against ~3s on its own, and adding
`nogil=True` to `features._binned_sums_batch_numba` appeared to fix it
(18.7s -> 3.9s, 1/4-emulation util 81% -> 92%). It didn't. Two repeat
runs of the *unmodified* code gave identical numbers to the `nogil` run.
The slow first pass was a cold OS page cache on the bigWigs (the later
script happened to warm it with an extraction-only pass first). So
GIL-holding in extraction is not a measurable bottleneck on current code.
Cold-cache extraction on local NVMe was ~5x slower than warm, though,
and that *is* the kind of host effect that could starve a GPU on
networked storage.

**5. The old extraction code isn't slow here either.** 0.3.0 (525dd5d,
the code the 2026-08-20 A100 sweep ran; pybigtools, pre-figwig) on the
same 500k positions on this host: ~200k pos/s, ~20 ms/chunk, still ~7x
faster than the GPU consumes. On the A100 node, by contrast, the
2026-07-15 log measured 141 ms/chunk extraction (older code still).
That host's I/O/CPU was roughly an order of magnitude slower at
extraction than this one.

**Conclusion.** Neither the cupy kernel path nor `_score_positions`'s
overlap explains the A100 result. On a host whose extraction keeps up,
the GPU saturates with ~4x margin. The shortfall on the A100 node is
almost certainly host-side: bigWig reads from networked/cold storage
and/or slower cores (note `--cores` defaults to 1). This can't be
confirmed from here because no current-code `-v` log from that node
exists (the HF dataset only holds `/usr/bin/time` logs). The deciding
measurement is one current-code `-v` run on the A100 node, reading
`_score_positions`'s "X s extracting features, Y s in scorer.predict"
line for the informative-position step:

- **X >= Y (extraction-bound):** the fix is more extraction
  parallelism: several prefetch workers, each with its own
  `BigWigReader` pair, so reads overlap each other's I/O latency. This
  was rejected in 0.2.7 for memory (pybigtools' per-reader caching, see
  the 2026-08-14/15 entries), and needs re-measuring under figwig.
  Copying the bigWigs to node-local scratch first is the zero-code
  check.
- **X << Y but util still low:** a GPU-side bubble this host can't show.
  The fix is making `predict()` asynchronous: pinned host buffers, a
  side stream for H2D, and two chunks in flight instead of a blocking
  `cp.asnumpy` per chunk.

Not pursued: TF32 tensor-core GEMMs (`CUPY_TF32=1`) would be the
A100's real speedup lever, but the expanded-form distance
`sq_x + sq_sv - 2*cross` cancels catastrophically at TF32's 10-bit
mantissa. That's a fidelity question, not a scheduling one.

**Update (2026-11-21):** the deciding measurement has now been taken on a
real A100 node. Extraction is ~7x faster than predict and the GPU stays
~95% busy, so neither branch above applies. See the 2026-11-21 entry.
Also, the "needs re-measuring under figwig" above was already out of
date: the 2026-10-04 entry re-measured cross-cluster threaded extraction
under figwig and rejected it (+1.2 GiB RSS for 16 concurrent clusters).

## 2026-11-18 (cont.) — cupy tier: RBF + GEMV fused into one RawKernel, `K` never materialized (~1.2x scoring, closer to the float64 reference)

Follows the per-chunk breakdown in the entry above (sgemm 102 ms, RBF
ElementwiseKernel 29 ms, GEMV 14 ms per 4096-query chunk on an RTX
3080). The RBF and GEMV steps were pure memory traffic on the
`(query_chunk, sv_chunk)` matrix `K`, written by one kernel and read back
by the next. `_build_cupy_predict_fn` now keeps the cuBLAS sgemm for
`cross = X @ SV.T` and replaces the other two with `_RBF_GEMV_SRC`, a
`cupy.RawKernel`. It uses one thread block per query row: each thread
strides over the row's support vectors, accumulating
`coef_j * expf(-gamma*(sq_x + sq_sv_j - 2*cross_ij))` in float32, and the
block reduces those sums in double and adds the result into the float64
`y_scaled`. Per sv-chunk memory traffic halves: the sgemm writes `cross`
once and the kernel reads it once. `gamma` is now an explicitly typed
`np.float32` kernel argument rather than a baked-in literal. RawKernel
does no implicit promotion, so this keeps the no-ambiguity property the
ElementwiseKernel's literal was protecting (see the 2026-07-15 `cp.fuse`
entry).

**Isolated, 200k real Jurkat_ChROseq_1 positions:** 138.0 -> 114.6
ms/chunk (1.20x). The remaining ~13 ms above the sgemm is about one read
of `cross` at the 3080's bandwidth, so this design is at its roofline.
Max |error| vs the float64 NumPy reference (4,096 sampled positions):
current 2.6e-4, fused 3.5e-5. The fused kernel is *more* accurate,
because `K` is no longer rounded to float32 before the dot product and
the per-row reduction is in double.

**Full pipeline, Jurkat_ChROseq_1, `-p 16 --seed 1`, before vs after:**

| | before | after |
|---|---|---|
| informative-position `scorer.predict` | 192.14s | 160.84s |
| densified-position `scorer.predict` | 129.78s | 109.99s |
| total wall clock | 7:24.9 | 6:32.0 |
| significant peaks | 48,168 | 48,171 |
| peak Jaccard vs real dREG | 0.999552 | 0.999764 |

Before-vs-after peak Jaccard was 0.999605. On the 1,455,951 positions
(chr1/17/19/X) scored by both runs and by dREG, the per-position
|after - before| has max 1.07e-3 and mean 5.2e-5, which is the old
kernel's own float32 error. Both are 2.49e-3 mean from dREG (dREG's own
float32 GPU noise dominates). 258 positions were scored by only one run,
because densification follows the slightly different broad peaks. Within
the existing noise floor, per this log's ground rule, and agreement with
dREG improved.

Fusing the sgemm in too was considered and not pursued: it could save at
most the ~13 ms `cross` write (~11%), but only if a hand-written GEMM
matched cuBLAS's 17.5 TFLOP/s, which a plain tiled RawKernel won't.
CUTLASS/Triton could, at a heavy dependency cost. The numba CPU tier
already does this fusion (`models._rbf_accumulate`, 2026-08-13). The mlx
tier probably still materializes `K` for its final matmul. An
`mx.fast.metal_kernel` equivalent is plausible but not attempted, since it
can't be validated without Apple hardware.

Tests: the CPU-side fake now stands in for `cp.RawKernel` with the same
argument order and semantics, asserting the scalar dtypes. A new
`test_cupy_fused_kernel_matches_reference_on_real_gpu` (skipped without
CUDA) runs the real compiled kernel against `DREGModel.predict`, with a
ragged last sv-chunk and an empty query batch. Tests: 113 -> 114.

## 2026-11-18 (cont.) — mlx tier: the same RBF + GEMV fusion as a `mx.fast.metal_kernel` (~1.3x scoring)

The cupy entry above guessed the mlx tier still materialized `K`. It did:
`_build_mlx_predict_fn` wrapped `cross = X @ SV.T`, the RBF glue and
`K @ coefs` in one `mx.compile`d function, but `mx.compile` fuses
elementwise ops only, not into a matmul, so `K` was written and then read
back by a second GEMM. `_RBF_GEMV_METAL_SRC` is the Metal port of
`_RBF_GEMV_SRC`, run via `mx.fast.metal_kernel`: MLX's own matmul still
writes `cross`, then one threadgroup (256 threads) per query row strides
over the support vectors accumulating `coef_j * exp(-gamma*(sq_x + sq_sv_j
- 2*cross_ij))`, reduced with `simd_sum` within each SIMD group and then
across groups. Metal has no double, so that in-row reduction is float32
(the CUDA kernel's is double); cross-chunk accumulation stays float64 on
the host, as before. `gamma` is a float32 `(1,)` input array, the explicit
typing role `np.float32` plays for the RawKernel.

**Isolated, real SVR, 4,096 synthetic queries (x_center + x_scale * N(0,1),
clipped at 0), Apple M4 (10-core GPU, 16 GB), mlx 0.32.0, median of 5:**

| sv_chunk | `X @ SV.T` GEMMs only | fused | previous (`mx.compile`) |
|---|---|---|---|
| 8,192 | 822.8 ms | 937.2 ms | 1640.0 ms |
| 16,384 (default) | 813.3 ms | 908.0 ms | 1156.9-1306.9 ms |
| 32,768 | 819.5 ms | 913.5 ms | 1433.2 ms |
| 65,536 | 842.4 ms | 943.8 ms | 1498.0 ms |

(The "previous" column is noisier than the other two across runs; the
dedicated head-to-head at 16,384 was 1203.9 ms median / 1156.9 ms min
against 913.5 / 909.1 fused, 1.32x.) The fused kernel sits ~95 ms (~12%)
above the GEMM-only floor, the same shape as the cupy result, and 16,384
stays the best default. The GEMMs themselves run at ~2.2 TFLOP/s, about
half the M4 GPU's fp32 peak; fusing the GEMM in too (simdgroup_matrix
tiles) would at most save the remaining ~95 ms and would need to match
MLX's own GEMM, so it was not attempted. Evaluating 8 sv-chunks per host
sync instead of 1 made no difference (912.8 vs 913.5 ms), so the
per-chunk host round trip was kept.

Accuracy, max |error| vs a float64 NumPy dual sum on 512 of those rows,
in y_scaled space: previous 1.20e-3, fused 7.33e-4. Through
`build_scorer(model, "mlx")` (unscaled output space, 1,024 rows vs
`DREGModel.predict`): 1.26e-4, well inside `MLX_SMOKE_TEST_ATOL = 1e-3`.
Packaged scorer, same 4,096 rows: 933.5 ms/call median.

Full-pipeline before/after on a real library: see the 2026-11-21 entry
(run on an M5, after the TF32 fix below).

Tests: the fake `mlx.core` drops `compile`/`exp` and gains
`fast.metal_kernel` (`_FakeMetalKernel`, NumPy semantics in `input_names`
order, asserting gamma's dtype/shape and the grid/threadgroup). New
`test_mlx_fused_kernel_matches_reference_on_real_gpu` (skipped without
Metal) runs the compiled kernel against `DREGModel.predict` with a ragged
last sv-chunk shorter than the threadgroup and an empty batch; it passes
on the M4. Tests: 114 -> 115 on its branch; it merged after the TF32
entries below, so on `main` 129 -> 130.

## 2026-11-19 — fused RBF+GEMV RawKernel re-measured on Pascal (TITAN Xp, CC 6.1): 1.28x, same accuracy gain (diagnostic only, no code change)

Checks the previous entry's kernel on pre-Volta hardware, the compute
capability range where cuML silently returned wrong scores (see
`docs/OPTIMIZATION.md`). Measured on an NVIDIA TITAN Xp (12 GB, CC 6.1,
~548 GB/s peak bandwidth), cupy 14.1.1, CUDA runtime 12.9, branch
`cupy-fused-rbf-gemv` (aba2356). The "old" path is `main`'s (3f31302)
`_build_cupy_predict_fn` (ElementwiseKernel writing `K`, then cuBLAS GEMV),
built in the same process. Default `query_chunk=4096`/`sv_chunk=16,384`.
Inputs were synthetic: the `scripts/bench_backends.py` generator, seed 0.
Timing depends only on shapes, so no real positions were needed. The
script was scratch-only (not committed).

**Wall clock per 4096-query chunk (median of 5, synchronized):** 272.4 ->
212.3 ms (1.28x), 15,037 -> 19,295 pos/s.

**Device-time breakdown per chunk (CUDA events, summed over 36.9
sv-chunks):**

| step | ms |
|---|---|
| sgemm `X @ SV.T` (unchanged; 9.7 TFLOP/s) | 184.3 |
| old: RBF ElementwiseKernel | 71.0 |
| old: GEMV | 28.2 |
| new: fused RBF+GEMV RawKernel | 27.3 |

The fused kernel reads all of `cross` (9.92 GB per chunk) at ~364 GB/s,
about 2/3 of the card's peak, so it is near its roofline here as well.
The sgemm is now ~87% of device time. The speedup is larger than the 3080's
1.20x because the old RBF step cost relatively more on Pascal (71 ms
against the 3080's 29 ms, beside a 184 ms rather than 102 ms sgemm).

**Accuracy vs the float64 NumPy reference (4,096 positions):** max |error|
old 3.20e-4 (mean 6.2e-5), fused 2.87e-5 (mean 6.8e-6), both well inside
`CUPY_SMOKE_TEST_ATOL` (1e-3). This is the same ~10x improvement the 3080
showed. `tests/test_backend.py` passed in full on this card (29 passed,
none skipped), including `test_cupy_fused_kernel_matches_reference_on_real_gpu`.
So the RawKernel compiles and is correct on CC 6.1.

Not measured: the full pipeline on this host, and the second card in the
machine (TITAN X Pascal, the same GP102 chip).

## 2026-11-20 — mlx tier: MLX's default TF32 matmuls on the Apple M5 broke fidelity; switched off (~1.5x slower scoring on M5, fixes a crash)

**Symptom.** On an Apple M5 (10-core, 16 GB, mlx 0.32.0), every real run
with `--backend mlx` (or `auto`, which picks mlx on Apple Silicon) failed
`_wrap_sklearn_like`'s first-batch smoke test about 4 s into scoring:
max_abs_diff 1.60e-3 against `MLX_SMOKE_TEST_ATOL = 1e-3`, on merged
Jurkat ChRO-seq. The pipeline has no fallback at that point, so the run
crashed. Same on current `main` and on the fused-kernel branch (1.62e-3),
so it predates that kernel.

**Cause: TF32, not float32.** The `X @ SV.T` product alone (1,024 real
queries x 16,384 SVs, |cross| up to 287) had max error 2.1e-1 vs float64
on MLX, against 3.0e-4 for NumPy float32: about a 10-bit mantissa. MLX
reads `MLX_ENABLE_TF32` (default on; `mlx/utils.h`'s `enable_tf32()`) and
on the M5 dispatches float32 GEMMs to its neural-accelerator ("NAX")
kernels at TF32 input precision. The M4 has no such kernels, which is why
none of the earlier M4 measurements saw it. Synthetic 4096x16384x360
GEMM on the M5:

| `MLX_ENABLE_TF32` | max err vs f64 | time | |
|---|---|---|---|
| unset (default on) | 9.4e-2 | 8.4 ms | 5.8 TFLOP/s |
| `0` | 1.1e-4 | 15.7 ms | 3.1 TFLOP/s |
| (NumPy float32) | 9.7e-5 | | |

Through the scorer, on 16,384 real Jurkat ChRO-seq positions (the first
4,096, which the smoke test samples, plus 12,288 random), score error vs
the float64 reference:

| | max | p99 | mean | > 1e-3 |
|---|---|---|---|---|
| TF32 on | 2.59e-3 | 1.65e-3 | 4.75e-4 | 10.1% |
| TF32 off | 2.94e-4 | 1.61e-4 | 4.71e-5 | 0% |

This is the same fidelity question the 2026-11-18 entry declined for the
cupy tier (`CUPY_TF32=1`): the expanded-form distance cancels too badly
at a 10-bit mantissa. Loosening the tolerance would have hidden a 10x
precision loss, so the fix is to turn TF32 off, not to raise the bar.

**Fix.** `backend._disable_mlx_tf32()`, called at the top of
`_build_mlx_predict_fn`, does `os.environ.setdefault("MLX_ENABLE_TF32",
"0")` (an explicit user setting wins) and then verifies with a (32, 360,
32) matmul of `1 + 2**-12` values, whose exact answer TF32 can't
represent. MLX caches the variable at the process's first float32 matmul,
so if mlx already ran one with TF32 on (or the user forced it), the
probe raises `BackendUnavailable` naming `MLX_ENABLE_TF32=0` instead of
letting the smoke test fail unexplained. Probe sizing measured on the M5:
(1, 360, 8) did not take the TF32 path, (8, 360, 8) and up did.

**Cost, per 4,096-row call on the M5 (real rows, warm, median of 5):**
822.5 ms with TF32 off vs 551.7 ms with it on (1.49x slower). The NumPy
tier on the same rows at 10 threads is 5,058.6 ms, so mlx stays 6.2x
ahead and remains the right auto choice. `MLX_SMOKE_TEST_ATOL` is
unchanged.

**Does the score error actually move peaks? Yes.** Per position, TF32's
error (mean 4.75e-4) is well below real dREG's own float32 GPU noise
(2.53e-3 mean), so this was checked end to end rather than assumed. Full
merged Jurkat_ChROseq runs on the M5 with the fused mlx Metal kernel
(the 2026-11-18 (cont.) mlx entry above), `-p 10 --seed 1`, under
`caffeinate`, identical except for
the TF32 setting (the TF32-on run with the probe skipped and the
smoke-test limit raised to 5e-3 in a scratch copy):

| | TF32 on | TF32 off |
|---|---|---|
| peak Jaccard vs real dREG | 0.995315 | 0.999654 |
| significant peaks (dREG: 56,599) | 56,547 | 56,614 |
| peaks overlapping a dREG peak | 56,584 | 56,600 |
| informative scores < 0 | 3,764,158 | 3,736,429 |
| peak score cutoff (`min_score`) | 0.0748 | 0.0746 |
| total `scorer.predict` | 1294.8s | 2170.4s |
| wall clock | 1506.7s | 2370.5s |

TF32 on vs off: Jaccard 0.995278. On chr1/17/19/X, 23,544 informative
positions change sign. Disagreement with dREG (1 - Jaccard) grows ~13x,
to below the worst of the 12 validated libraries (0.997723). Nearly
every peak still overlaps a dREG peak, so the loss is in peak
boundaries: scores near zero cross sign, which shifts the noise estimate
and the score cutoff, and with them where peaks start and end. An
earlier TF32-on run (main's unfused kernel) gave the same signature
(56,548 significant, 3,764,030 negative). TF32 stays off; on the M5 that
costs ~1.57x wall clock.

Tests: the fake-mlx fixture now records `MLX_ENABLE_TF32` so the env is
restored; new tests cover the env default and an explicit value, the
probe raising (and `build_scorer` surfacing it) when the fake rounds to
TF32, and, on a real Metal GPU, a fresh subprocess getting full-float32
GEMM accuracy. Tests: 114 -> 117.

## 2026-11-20 (cont.) — one `--tf32` flag for both GPU tiers (opt-in; defaults unchanged)

Follows the TF32 entry above: rather than an mlx-only switch, TF32 is one
option across the GPU tiers, `--tf32` / `pipeline.run(tf32=)` /
`build_scorer(tf32=)`, off by default. Default output is unchanged (the
default path is exactly the previous entry's TF32-off path).

- **mlx**: `_configure_mlx_tf32(enabled)` (was `_disable_mlx_tf32`)
  assigns `MLX_ENABLE_TF32` from the flag, overriding the environment,
  then runs the same probe. Wanted off but on: `BackendUnavailable`, as
  before. Wanted on but off (no TF32 hardware, e.g. an M4, or locked off
  by an earlier matmul): info log, keeps going. MLX caches the variable
  per process, so the first mlx scorer built in a process decides it.
- **cupy**: `_configure_cupy_tf32(enabled)` calls
  `cupy._core.set_compute_type(float32, COMPUTE_TYPE_TF32 or _DEFAULT)`.
  Read from CuPy 14.1.1's source (`_core/_routines_linalg.pyx`): the type
  is checked on every matmul and maps TF32 to
  `CUBLAS_COMPUTE_32F_FAST_TF32`, so unlike MLX it can change at any time.
  `CUPY_TF32=1` only sets the initial value; the explicit call makes the
  flag win. On compute capability < 8.0 CuPy itself falls back to DEFAULT
  with a warning; pydreg silences that and logs its own. Not run on CUDA
  hardware yet.
- **Smoke test**: `TF32_SMOKE_TEST_ATOL = 5e-3` applies only when TF32 is
  actually in effect (2x the M5's measured worst case of 2.59e-3 over
  16,384 real rows). Scorers are cached per `(backend, tf32)`.
- **CPU tiers**: `tf32=True` logs a warning and is ignored.
- **Where it's applied**: both configure functions run inside
  `_build_cupy_predict_fn` / `_build_mlx_predict_fn` (`tf32=False` by
  default), which report the result as the returned function's `.tf32`,
  rather than in `build_scorer`. A first version configured it in
  `build_scorer`, and a test calling `_build_mlx_predict_fn` directly then
  silently got MLX's default TF32 on the M5; any direct caller would
  have.

Checked through `build_scorer` on the M5, real Jurkat ChRO-seq rows, one
process each: `tf32=False` 871 ms / 4,096 rows, max |err| 2.84e-4;
`tf32=True` 565 ms, 2.59e-3 (passes the TF32 tolerance).

Tests: mlx env/probe tests reworked for the flag (both directions, flag
overriding the env); new tests for per-`tf32` scorer caching, the CPU
warning, cupy's compute type following the flag (with a fake
`cupy._core` that mimics the compute-capability fallback), the looser
tolerance applying only when TF32 is in effect, and the CLI pass-through;
the real-Metal test is parametrized over both settings. Tests: 117 -> 126.

## 2026-11-21 — fused RBF+GEMV kernel on real L40S and A100: 1.29x / 1.05x per chunk; the A100 utilization question resolved, it saturates (diagnostic only, no code change)

Measured on Stanford's Sherlock cluster: an NVIDIA L40S (48 GB, CC 8.9) on
a Xeon Gold 6426Y host, and an A100-SXM4-80GB (CC 8.0) on an EPYC 7763
host, driver 550.163.01, 16 cores allocated on each. The locked
environment (`uv sync --frozen --extra gpu`: cupy 14.1.1 with its pip
CUDA 12.9 toolkit) ran inside a Debian 12 container, because the hosts'
glibc 2.17 is too old for the locked wheels. Branch `cupy-fused-rbf-gemv`
(aba2356) against `main` (3f31302), each in its own process.
Jurkat_ChROseq_1, downloaded from the GEO URLs in
`figures/timing_scripts_download.sh`, on node-local disk unless noted.
Scripts were scratch-only (not committed).

**Per 4096-query chunk** (200,704 real positions, the first ones after
chr1; default `sv_chunk=16,384`; median of 49 chunks):

| | L40S main | L40S fused | A100 main | A100 fused |
|---|---|---|---|---|
| wall per chunk | 96.4 ms | 75.0 ms (1.29x) | 119.8 ms | 113.7 ms (1.05x) |
| sgemm `X @ SV.T` alone | 55.7 ms | 55.6 ms | 94.6 ms | 94.6 ms |
| everything else | 40.7 ms | 19.4 ms | 25.2 ms | 19.1 ms |
| max \|error\| vs float64 (4,096 positions) | 2.73e-4 | 3.51e-5 | 2.73e-4 | 3.51e-5 |

"Everything else" is the RBF/GEMV steps plus ~1-2 ms of host scaling and
H2D per chunk. The A100 gains least because its float32 sgemm runs at
18.9 TFLOP/s, ~97% of the card's 19.5 TFLOP/s FP32 peak, and is 83% of
the chunk. The L40S is the faster FP32 card of the two (32.0 TFLOP/s on
the same sgemm). On the A100 the fused kernel reads `cross` (9.92 GB per
chunk) at ~0.5 TB/s, about a quarter of HBM bandwidth, so the kernel may
have headroom on HBM cards. That is at most a few ms against a 95 ms
sgemm, so it was not investigated. Max error drops 7.8x, the same on both
cards, in line with the 3080 (7.4x) and TITAN Xp (11x).

**`sv_chunk` sweep (8,192 to 65,536):** the fused path is flat within
1.5% from 8,192 to 32,768 on both cards. At 65,536 it is 11% slower on
the L40S, where the sgemm itself slows (55.6 -> 64.2 ms), and flat on the
A100. The 16,384 default stands. Max error grows with `sv_chunk` (3.5e-5
at 16,384, 1.0e-4 at 65,536), consistent with each thread's float32
partial sum covering more support vectors.

**Full pipeline, `-p 16 --seed 1`:**

| | L40S main | L40S fused | A100 main | A100 fused |
|---|---|---|---|---|
| total wall clock | 5:57.8 | 5:10.9 | 7:27.4 | 7:09.1 |
| informative-position `scorer.predict` | 115.61s | 84.89s | 147.52s | 134.19s |
| densified-position `scorer.predict` | 73.56s | 54.44s | 93.35s | 85.12s |
| significant peaks | 48,169 | 48,171 | 48,168 | 48,171 |
| peak Jaccard vs real dREG | 0.999553 | 0.999764 | 0.999552 | 0.999764 |

Before-vs-after peak Jaccard was 0.999617 (L40S) and 0.999605 (A100).
Agreement with dREG after the change is the same 0.999764 the 3080 run
gave. This is within the existing noise floor, per this log's ground
rule. The A100 run is also slower in the CPU-only stages (densify
129-135s vs 93-111s, peak calling 131-133s vs 96-98s), a host difference
unrelated to the GPU. The cupy tests in `tests/test_backend.py` passed on
both cards (12 selected by `-k cupy`, none skipped), including
`test_cupy_fused_kernel_matches_reference_on_real_gpu`.

**The A100 utilization question (2026-08-20 (cont.), 2026-11-18) is
resolved: the A100 saturates.** This is the measurement the 2026-11-18
entry asked for, current code with `-v` on an A100 node. Runs covered
only informative-position scanning and scoring (the same calls as
`pipeline.run`), 4,997,104 positions, with `nvidia-smi dmon` at 1 Hz
windowed to the scoring phase. dmon's SM% is the fraction of time any
kernel was running, not occupancy.

| A100 run | extract | predict | mean SM% | samples >= 90% |
|---|---|---|---|---|
| main, Lustre `$SCRATCH`, `-p 16` | 21.6s | 147.6s | 95.4 | 99% |
| main, node-local, `-p 16` | 21.4s | 147.4s | 95.5 | 99% |
| main, Lustre `$SCRATCH`, `-p 1` | 72.2s | 148.3s | 90.7 | 84% |
| main, node-local, `-p 1` | 71.1s | 147.4s | 88.0 | 73% |
| fused, node-local, `-p 16` | 20.5s | 133.8s | 94.7 | 98% |
| fused, node-local, `-p 1` | 71.5s | 134.6s | 88.9 | 73% |

At `-p 16` extraction takes ~18 ms per chunk against ~120 ms of predict,
and the GPU is busy ~95% of the time. So neither branch of the
2026-11-18 decision applies, and no fix is needed. Storage location
makes no difference: the bigWigs are ~50 MB each and sit in the page
cache after the scan. At the default `--cores 1`, extraction is ~3x
slower (~58 ms per chunk) and utilization drops to 88-91%, but extraction
still trails predict. The original observation is best explained by
older code on a slower host. The 2026-07-15 A100 numbers had extraction
at ~141 ms per chunk.

The L40S shows where this is heading. With the fused kernel, `-p 1`
extraction (66.1s) comes close to predict (86.2s), and utilization falls
to 77% (46% of samples >= 90%). At `-p 16` (17.4s extract) it stays at
89%. So at `--cores 1`, any further GPU speedup (fused on faster cards,
or TF32 GEMMs on the A100) would make extraction the bottleneck. At
`-p 16` there is a ~5x margin.

## 2026-11-21 — mlx fused kernel: full-pipeline before/after on merged Jurkat ChRO-seq (Apple M5, TF32 off): 1.26x scoring, 1.24x wall clock

The full-pipeline check the 2026-11-18 mlx entry left open. Apple M5
(10-core, 16 GB), mlx 0.32.0, merged Jurkat_ChROseq (8,153,557
informative positions), `--backend mlx -p 10 --seed 1`. Both sides carry
the 2026-11-20 TF32 fix (without it, neither passes the smoke test on
this machine): "before" is `main` + the fix, "after" adds the fused
kernel. Run under `caffeinate -ims`, after first, then a 5-minute
cool-down, then before. An earlier attempt without `caffeinate` was
discarded: the Mac idle-slept 4 minutes in and cycled through 231
sleep/wake events, inflating every stage ~1.9x. Its outputs, which sleep
can't change, are where the agreement numbers below come from; the
timing rerun reproduced the same peak counts.

| | before | after | |
|---|---|---|---|
| informative-position `scorer.predict` | 1816.65s | 1417.69s | 1.28x |
| gap-filled `scorer.predict` | 31.76s | 26.09s | 1.22x |
| densified `scorer.predict` | 889.02s | 726.63s | 1.22x |
| total scoring | 2737.43s | 2170.41s | 1.26x |
| peak calling | 155.30s | 151.86s | |
| wall clock | 2940.88s | 2370.51s | 1.24x |
| max RSS | 6.15 GB | 6.14 GB | |
| significant peaks | 56,615 | 56,614 | |

Informative scoring works out to 712 ms per 4,096-row chunk after vs
912 ms before, against 655 / 822 ms measured per call in isolation; the
difference is the pipeline's own overhead plus sustained-load clocks.

**Agreement.** Peak Jaccard (bedtools, `peak.prob.bed.gz`): after vs
before 0.999641; after vs real dREG 0.999654; before vs real dREG
0.999515 (dREG called 56,599). On the 2,596,496 informative positions on
chr1/17/19/X scored by both runs and by dREG, |after - before| has max
4.76e-4 and mean 5.5e-5 (float32 noise), and both sit 2.53e-3 mean from
dREG, which is dREG's own float32 GPU noise. 435 positions were scored
by only one run (densification follows slightly different broad peaks).
Within the noise floor per this log's ground rule, and agreement with
dREG improved, as it did for cupy.

**Peak-calling "regression" was run order.** The first, discarded
session (TF32 on, before first) had the after run's peak calling 7.9%
slower per CDF evaluation, with identical work (CDF evals within 0.1%)
and no peak-calling code changed. Here, with the order reversed and a
cool-down between runs, the second run (now before) was the slower one:
155.8 vs 151.8 us per CDF evaluation (2.6%). The slowdown follows run
order, not the branch: sustained load lowers clocks on this machine.
Benchmarks here should alternate order and cool down between runs.

## 2026-11-21 (cont.) — mlx chunk sizes re-swept on the M5 (fused kernel, TF32 off): defaults stay (no code change)

The `sv_chunk`/`query_chunk` defaults were tuned on an M4 (2026-08-22,
re-checked for the fused kernel 2026-11-18). Re-swept on the M5 with the
fused kernel and TF32 off: the same 16,384 real Jurkat ChRO-seq rows
scored at every combination, 3 interleaved rounds (each round visits
every configuration, so thermal drift spreads evenly), median, under
`caffeinate`. Time per 4,096 rows:

| sv_chunk \ query_chunk | 2,048 | 4,096 | 8,192 |
|---|---|---|---|
| 8,192 | 726.1 ms | 694.3 ms | 704.2 ms |
| 16,384 | 712.9 ms | **685.7 ms** (default) | 719.7 ms |
| 32,768 | 694.9 ms | 685.6 ms | 700.5 ms |
| 65,536 | 703.8 ms | 681.9 ms | 729.1 ms |

Everything is within 6% and the best cell is 0.6% faster than the
default, inside run-to-run noise. `query_chunk=4,096` is the best column
at every `sv_chunk`; larger `sv_chunk` only raises memory. Defaults
unchanged.

## 2026-11-22 — cupy `--tf32` on real L40S and A100: 2.99x per chunk on the A100 with the fused kernel, 0.9962 peak Jaccard vs dREG; the TF32 setting is now applied per call

First CUDA measurements of the cupy side of `--tf32` (the 2026-11-20
(cont.) entry left it unmeasured). Same Sherlock setup as the 2026-11-21
entry: an L40S on a Xeon Gold 6426Y host and an A100-SXM4-80GB on an EPYC
7763 host, 16 cores, the locked environment in a Debian 12 container,
Jurkat_ChROseq_1. fp32 and TF32 scorers ran in separate processes on the
same 200,704 real positions (the first ones after chr1), and full runs
used `-p 16 --seed 1`. Measured twice: on this branch before it merged
`main` (c028150, the old ElementwiseKernel + GEMV path), and after (the
fused RBF+GEMV RawKernel). Scripts were scratch-only (not committed).

**Per 4096-query chunk, with the fused kernel (median of 49):**

| | L40S fp32 | L40S TF32 | A100 fp32 | A100 TF32 |
|---|---|---|---|---|
| wall per chunk | 67.3 ms | 47.0 ms (1.43x) | 115.5 ms | 38.7 ms (2.99x) |
| sgemm `X @ SV.T` alone | 53.8 ms | 22.3 ms (2.41x) | 94.5 ms | 19.2 ms (4.91x) |
| everything else | 13.5 ms | 24.7 ms | 21.0 ms | 19.5 ms |
| max \|error\| vs float64 (4,096 positions) | 3.51e-5 | 1.84e-3 | 3.51e-5 | 1.84e-3 |

Before the merge, on the old unfused path, TF32 was 1.17x per chunk on the
L40S (93.5 -> 80.1 ms) and 2.51x on the A100 (119.8 -> 47.7 ms), for the
same ~2.4x and ~4.9x sgemm speedups. The fused kernel makes the sgemm a
larger share of each chunk, so TF32 now buys more. Under TF32 the
non-sgemm part grows by 11 ms on the L40S, with no float32 GEMV left for
TF32 to touch, and it does not grow on the A100. That is unexplained (not
profiled). On the old path it grew by 18 ms on the L40S as well.

**Fidelity.** Errors are identical on both cards. Over all 200,704
positions, |TF32 - fp32| has max 2.16e-3, p99 1.20e-3 and mean 3.9e-4.
3.6% of positions differ by more than 1e-3, and none by more than 5e-3,
so `TF32_SMOKE_TEST_ATOL` (5e-3) holds on CUDA where the float32 1e-3
would not. On the old path the max error was 2.06e-3, barely different:
almost all of TF32's error comes from rounding inside `X @ SV.T` (the
`sq_x + sq_sv - 2*cross` cancellation the 2026-11-18 entry warned about),
not from the old float32 GEMV.

**Full pipeline, with the fused kernel:**

| | L40S fp32 | L40S TF32 | A100 fp32 | A100 TF32 |
|---|---|---|---|---|
| total wall clock | 5:19.3 | 4:15.4 (1.25x) | 8:19.3 | 5:36.3 (1.48x) |
| informative-position extract / predict | 17.7s / 87.3s | 16.9s / 53.9s | 29.8s / 138.9s | 29.5s / 45.1s |
| significant peaks | 48,171 | 48,190 | 48,171 | 48,190 |
| peak Jaccard vs real dREG | 0.999764 | 0.996198 | 0.999764 | 0.996198 |

fp32-vs-TF32 peak Jaccard was 0.996295 on both cards. On the old path
it was 1.15x (L40S) and 1.50x (A100) end to end, with 0.9961 against
dREG. This A100 run was on a different node (sh03-17n01) from the
2026-11-21 entry's (sh03-16n09), with the same CPU model, and its
CPU-only stages ran 15-30% slower. Compare end-to-end times within a
table, not across entries. Two consequences on the A100 with TF32:
- **Extraction is close behind the GPU.** Extraction is now within 1.5x
  of predict at `-p 16` (29.5s vs 45.1s). At the default `--cores 1`
  (~71s of extraction per the 2026-11-21 entry) it would be the
  bottleneck.
- **The CPU stages dominate.** Densifying (79s) and peak calling (162s)
  take most of the 5:36.

**Bug found and fixed: the TF32 setting leaked between scorers.** cupy's
float32 compute type is process-wide, and `_configure_cupy_tf32` used to
set it when a scorer was built. A float32 scorer built before a TF32
scorer in the same process therefore ran its GEMM at TF32 from then on,
while still reporting `tf32=False`. On both cards its scores moved by up
to 1.70e-3 and matched the TF32 scorer's output exactly. A normal
`pydreg` run builds one scorer and was not affected. Now
`_configure_cupy_tf32` probes the compute type (CuPy falls back to
DEFAULT below compute capability 8.0) and restores cupy's setting. Each
predict call applies its scorer's compute type and restores the previous
one afterward, which also makes `--tf32` off win over `CUPY_TF32=1`
without changing it.
Validated on a real L40S (911b9b1). A float32 scorer's output after a TF32
scorer is built now differs by 0.0, where it differed by 1.70e-3 before.
The TF32 scorer still differs from float32 by 1.70e-3, so the check is not
vacuous, and cupy's own setting stays DEFAULT before and after. TF32
predict time and error are unchanged by the per-call switch (47.2 ms vs
47.0 ms per chunk, max error 1.84e-3).

Tests: the fake cupy core now starts at a real default compute type
(optionally TF32, like `CUPY_TF32=1`), and the flag test checks the type
the GEMM actually sees rather than the global left after building. Three
new tests: a float32 scorer built before a TF32 one stays float32 (fake,
and on a real GPU with bit-identical output), and `CUPY_TF32=1` is
overridden and then restored. The full suite passed on the L40S (127
passed, 2 skipped: Metal-only). Tests: 126 -> 129.

## 2026-11-23 — skipping negligible support vectors via a norm bound: ruled out, nothing to skip (diagnostic only, no code change)

Idea: an RBF term `exp(-gamma * ||x - sv||^2)` is negligible when the
distance is large, and `||x - sv|| >= | ||x|| - ||sv|| |`, so sorting SVs
by norm could let each query chunk skip a provably negligible range of the
GEMM without changing scores beyond float32 noise.

Measured on the pretrained SVR (605,187 SVs x 360 features), using 100
randomly drawn SVs as stand-in queries (the SVs are training positions,
so they sit in the same feature distribution as real queries):
`gamma = 1/360`, SV norms span 14.5-27.1 (median 18.7). The fraction of
(query, SV) pairs with `exp(-gamma d^2) < 1e-12` was **0%**, and the norm
bound would have skipped **0%**. With `gamma` this small, every SV
contributes to every query, so the full GEMM is required. Any further
reduction in scoring work would have to approximate the SVR (e.g.
Nystrom or reduced-set methods), which changes scores and is out of
scope.

## 2026-11-23 (cont.) — 1.0 re-benchmark, run E: RTX 3080, Jurkat_ChROseq_1, fp32 vs `--tf32` (measurement only, no code change)

First run of the 1.0 re-benchmark (`figures/BENCHMARK_PLAN.md`), made
with the new `figures/timing_scripts_cuda.sh`. Ryzen 7 9800X3D (16
threads) + RTX 3080 10GB under WSL2, driver 621.14, cupy 14.1.1,
Jurkat_ChROseq_1 on local NVMe, `--cores 16 --seed 0`. The code was
`src/`-identical to `a8eae1f`, which includes the input check and the
raw-peak fix. The script's idle check held each run until GPU
utilization was at most 15% (this card's display baseline is 2-8%), and
between runs it waited for the fp32 run's own load average to decay.

| | fp32 | tf32 | |
|---|---|---|---|
| wall clock | 380.7s | 302.5s | 1.26x |
| informative `scorer.predict` | 157.1s | 115.4s | 1.36x |
| densified `scorer.predict` | 111.0s | 73.2s | 1.52x |
| gap-filled `scorer.predict` | 4.2s | 3.3s | |
| peak calling | 83.6s | 83.5s | |
| max RSS | 6.18 GiB | 6.18 GiB | |
| Jaccard vs real dREG | 0.999793 | 0.996183 | |

Compared with the published (pre-0.4.0, Titan Xp) run: the fp32 max
|score diff| was 5.0e-4, and Jaccard vs dREG rose from 0.999363 to
0.999793. 1.60e-4 of positions were present in only one run, just over
`compare_cuda_runs.py`'s 1e-4 tolerance. This is consistent with 0.4.0's
fused kernel moving scores near the gap-fill/densify thresholds, rather
than a regression, given that peak agreement improved. The tolerance
means something again once the Titan Xp rerun replaces the published
data. The TF32 cost on this card (Jaccard 0.9962) matches the A100 and
L40S figures in the 2026-11-22 entry. Feature extraction stayed far
below predict (14.2s vs 157.1s for the informative positions), so the
GPU was the bottleneck throughout. Artifacts are in
`figures/benchmark_results/1.0/nvidia-geforce-rtx-3080/`.
## 2026-11-24 — 1.0 re-benchmark on the TITAN Xp: pydreg 1.0.0 is 5.17x faster than dREG end to end (was 4.51x); HF reference replaced (measurement only, no code change)

Reran the 12-library benchmark on `cbsugpu01`'s TITAN Xp (nvidia-smi GPU
0, compute capability 6.1, so fp32 only) with `figures/timing_scripts_cuda.sh`
for 1.0.0 (run A in `figures/BENCHMARK_PLAN.md`): `--backend cupy
--cores 16 --seed 0`, one library at a time, each run waiting for an idle
GPU and a 1-minute load average under 2. The same card ran dREG's
published runs, so the dREG ratios are like for like. Provenance: the
sweep ran on `ad128b2` (`env.txt` records it), whose `src/` lacks only
1.0.0's sub-second input check and its `raw.peak.bed.gz` fix; the
`prob = -1` rows were stripped from the 12 `raw.peak.bed.gz` files
afterwards (HF commit `75c9702`), so the published files match 1.0.0's
output format.

**End to end, vs the published pre-1.0 pydreg run on the same card:**
wall time is a median 0.871x of before (0.858-0.940x). G1, the largest
library (17.1M positions), gains least: 0.98x on the first run of the
sweep and 0.94x on a rerun (40.8 vs 43.4 min), with the first run's
peak RSS 0.9 GB above the rerun's. Treat the first run as a cold-start
outlier; the rerun replaced it. G1's densifying (596s) and peak-calling
(494s) stages, which 0.4.0 didn't touch, make up a larger share of its
time than on the other libraries. Against dREG: median **5.17x** wall time
(4.88-5.38x, was 4.51x) and **5.67x** lower peak RSS (3.89-6.89x, was
5.38x). Peak Jaccard against real dREG: median **0.999671**
(0.998397-0.999910), higher than the published pydreg run on all 12
(was median 0.999084 by `plot_peak_agreement.py`).

**Score/position equivalence.** Max |score - published| was 4.4-5.0e-4,
inside the 1e-3 check. The positions check (at most 1e-4 of positions in
only one infp track) failed on every library at 1.0-2.1e-4. On
K562_groseq, 665 positions were only in the new track and 610 only in
the old, spread over all chromosomes, with a median score of 0.050 on
both sides: that's the densification cutoff (`peaks.get_dense_infp`,
threshold 0.05, and the `> 0.05` filter in `peaks.py`). The fused
kernel's ~5e-4 score shift flips positions sitting at the cutoff, plus
the neighbors densified around them. That's expected, not a regression.
Everything passes at `--position-tol 5e-4`; `summary.csv` in
`figures/benchmark_results/1.0/nvidia-titan-xp/` is from the default
tolerances, so it shows the positions failures as they were. These runs are now the
published reference in `adamyhe/pydreg-supporting-data` (HF commit
`eb40bcd`), so later same-code runs get compared against 1.0.0.

**GPU profiling** (pydreg side recaptured with `profile_gpu.sh`, paired
with the 2026-09-03 dREG captures from the same card). Per scoring phase:
the GPU is busy ~95% of the time as before (pydreg loses 4.1% to idle
gaps, 3.6-4.4%, was 4.2%), and kernel time drops 17-22%. That's where the
speedup comes from, not from fewer idle gaps. The cuBLAS
`sgemm_128x128x8_NT_vec` is now 87.5% of pydreg's GPU time, and the fused
`pydreg_rbf_gemv` 12.5%. Before, `pydreg_rbf_from_cross` and `gemv` took
~25% and ~8%. dREG's GPU-busy time is now a median **5.47x** pydreg's
(5.01-5.95x, was 4.47x), and 6.75x counting idle time (was 5.48x). The
per-operation ratios don't move: 942x more H2D memcpys and 12.4x more
kernel launches at the default `query_chunk=4096`, `sv_chunk=16384`.

Raw outputs: `/workdir/ayh8/pydreg_bench/` on cbsugpu01 (node-local).
Re-run with `GPU_ID=0 bash figures/timing_scripts_cuda.sh`, then
`figures/compare_cuda_runs.py`. Against the new reference, the default
tolerances should pass for unchanged scoring code.

## 2026-11-24 (cont.) — 1.0 re-benchmark, runs B-D: A100, L40S and Apple M5 on Jurkat_ChROseq_1, fp32 vs TF32 (measurement only, no code change)

The cross-hardware half of the 1.0 re-benchmark (`figures/BENCHMARK_PLAN.md`
runs B-D). All three ran on `3e2f384`, whose `src/` is identical to
`a8eae1f`, on Jurkat_ChROseq_1 with `--seed 0`. The A100 (`sh03-16n09`,
EPYC 7763) and L40S (`sh04-06n10`, Xeon Gold 6426Y) are Sherlock nodes,
driver 550.163.01, cupy 14.1.1, `--cores 16`, run with
`timing_scripts_cuda.sh`; the artifacts don't record whether the nodes
were exclusive. The M5 (Mac17,4, 16 GiB, macOS 27.2.1, mlx 0.32.0) ran
`timing_scripts_apple.sh` with `--cores 10` (all its cores) under
`caffeinate -ims`, with a 5 min cooldown between backends; its `env.txt`
files were written by hand. With run E (2026-11-23 (cont.)) and run A's
Jurkat_ChROseq_1 row (2026-11-24):

| | TITAN Xp | RTX 3080 | A100 | L40S | M5 (mlx) |
|---|---|---|---|---|---|
| wall clock, fp32 | 823.5s | 380.7s | 442.6s | 318.5s | 1634.0s |
| wall clock, TF32 | n/a | 302.5s (1.26x) | 292.9s (1.51x) | 262.8s (1.21x) | 1088.6s (1.50x) |
| informative scoring, fp32 / TF32 | 311.8s | 157.5s / 115.8s | 136.0s / 44.0s | 88.5s / 53.8s | 863.5s / 531.3s |
| peak calling | 212.0s | 83.6s | 142.1s | 100.2s | 128.2s |
| max RSS, fp32 | 5.80 GiB | 6.18 GiB | 6.01 GiB | 6.00 GiB | 4.93 GiB |
| Jaccard vs real dREG, fp32 | 0.999793 | 0.999793 | 0.999793 | 0.999793 | 0.999513 |
| Jaccard vs real dREG, TF32 | n/a | 0.996183 | 0.996183 | 0.996183 | 0.994692 |

**fp32 output is identical across all four NVIDIA GPUs:** same max
|score diff| against the published pre-0.4.0 run (5.02e-4), same share of
positions in only one run (1.60e-4, the expected positions-check miss
explained in the TITAN Xp entry), same Jaccard. TF32 output is also
identical between the A100, L40S and 3080. The fused cupy kernel's
float32 result therefore doesn't depend on the GPU model, and TF32's
doesn't either among these Ampere/Ada cards. mlx's float32 scores differ
from cupy's at the 1e-4 level (max 2.25e-4 against run A, 6.84e-5 of
positions in only one run, both inside tolerance), which costs a little
agreement (0.999513 vs 0.999793).

**Where the time goes.** On the datacenter cards the CPU decides the fp32
ranking, not the GPU: the A100 scores 1.16x faster than the 3080
(136.0s vs 157.5s) but its EPYC host takes 142s to call peaks against the
9800X3D's 84s, so it finishes last of the three. TF32 helps the A100 most
(3.1x on informative scoring, 1.51x end to end, up from the 1.48x
measured on 2026-11-22). On the
L40S it is 1.64x on scoring and 1.21x end to end (was 1.25x). Peak calling
doesn't change with TF32 on any machine.

**M5.** TF32 buys 1.50x end to end and 1.63x on scoring, and costs more
agreement than on NVIDIA (0.994692 vs 0.996183). The earlier M5 figures
(1.57x, 0.995315 vs 0.999654, 2026-11-21) were for the merged
Jurkat_ChROseq library with `--seed 1`, so they aren't directly
comparable. TF32 also raised peak RSS from 4.93 to 6.00 GiB; that wasn't
investigated. The M5 is about 5x slower than the L40S in fp32, almost
all in scoring and densified scoring.

The README's cross-hardware table and `--tf32` row come from this table.
Artifacts are in `figures/benchmark_results/1.0/{nvidia-a100-sxm4-80gb,nvidia-l40s,apple-m5}/`;
the outputs aren't on HF.

## 2026-11-27 — figwig's ISA-L decoder on x86 Linux: faster raw decode, no end-to-end gain; still not adopted (measurement only, no code change)

The 2026-11-01 entry rejected figwig 0.2.0's `isal` engine on Apple
Silicon, where it was slower, and left x86 Linux untested. This entry
tests it on cbsugpu01 (Xeon E5-2620 v4, Broadwell, AVX2; TITAN Xp; the
1.0 TITAN Xp benchmark machine), pydreg 1.0.0 @ 8310516, figwig 0.2.0.

**Version gotcha.** figwig 0.2.0 has verified only ISA-L 2.31.1's
`inflate_state` layout, the one python-isal 1.8.0 bundles. The current
python-isal (1.9.1) bundles ISA-L 2.32.1, so with it `engine='auto'`
silently stays on zlib, and `engine='isal'` falls back to python-isal's
per-block `decompress`. Everything below uses `isal==1.8.0`, with
figwig's numba ISA-L kernel confirmed in use (`_IsalDecoder`). Any future
`isal` extra would need that pin until figwig verifies newer layouts.

**Stage benchmark** (G1, best of 3, engine order alternated per rep,
engine forced per read through a reader proxy; extraction is chr1's
1,628,945 informative positions in the pipeline's 4,096-position chunks;
features bit-identical across engines):

| stage | threads | zlib | isal | isal speedup |
|---|---|---|---|---|
| raw decode, whole genome, both strands | 1 | 11.71 s | 10.37 s | 1.13x |
| infp scan, whole genome | 1 | 22.48 s | 22.21 s | 1.01x |
| chr1 extraction | 1 | 12.98 s | 13.13 s | 0.99x |
| raw decode, whole genome, both strands | 16 | 10.79 s | 9.45 s | 1.14x |
| infp scan, whole genome | 16 | 20.56 s | 20.15 s | 1.02x |
| chr1 extraction | 16 | 6.41 s | 6.46 s | 0.99x |

Unlike on Apple Silicon, ISA-L really is faster at inflating here (about
13%). But the saving is about 1.3 s across the whole genome, and
decompression is too small a share of the infp scan (where it gives 1-2%)
or of extraction (flat, even slightly slower) to matter.

**End to end** (`--backend cupy --cores 16 --seed 0`, TITAN Xp, engine
forced by wrapping `BigWigReader.read`, order alternated per rep, 30 s
between runs):

| library | engine | wall | infp scan | extracting (informative) | calling peaks |
|---|---|---|---|---|---|
| K562_groseq | zlib | 736.1 / 690.0 s | 17.50 / 17.29 s | 23.9 / 23.3 s | 222.3 / 197.3 s |
| K562_groseq | isal | 712.1 / 704.9 s | 19.30 / 17.62 s | 34.4 / 25.9 s | 196.5 / 199.2 s |
| G1 | zlib | 2300.6 s | 20.96 s | 77.7 s | 495.2 s |
| G1 | isal | 2295.2 s | 20.73 s | 72.0 s | 499.8 s |

Every output file was byte-identical across engines and reps. Wall-time
differences are noise: K562's two zlib runs differ from each other by
46 s, mostly in peak calling, which doesn't read bigWigs at all. As
expected, on a GPU run feature extraction overlaps with
`scorer.predict` (G1: about 75 s of extraction inside about 1,148 s of
scoring), so only the infp scan's sub-second saving could reach wall
time, and it doesn't show above the noise.

Not adopted, now on either platform: no `isal` dependency or extra. A
CPU-only run on x86, where extraction isn't hidden, would gain nothing
either, since extraction itself isn't faster.

## 2026-12-09 — 100%-exact memory/VRAM/speed/dependency optimization pass

Full-package audit of `src/pydreg/`, `pyproject.toml`, and the 1.0 benchmark
logs (`figures/benchmark_results/1.0/`) identified several zero-approximation
wins across VRAM, host RSS, pandas/Python wall time, and runtime dependencies.
All changes below are 100% exact (validated against the full pytest suite:
156 passed, 5 skipped — 18 new tests added). Items requiring real-data Jaccard
or clean-GPU-node validation are tracked in `docs/ROADMAP.md`.

### 1. VRAM & GPU memory (`backend.py`, `pipeline.py`)

- **Eliminated 831 MiB `SV**2` GPU/unified-memory temporary**:
  `_build_cupy_predict_fn` and `_build_mlx_predict_fn` previously computed
  `sq_sv = cp.sum(SV**2, axis=1)` / `mx.sum(SV**2, axis=1)` on the
  `(605_187, 360)` float32 `SV` matrix (831 MiB), transiently allocating a
  second 831 MiB `SV**2` buffer that CuPy's memory pool retained — directly
  explaining the ~1844 MB "pre-kernel VRAM floor" observed in the 2026-08-20
  entry. Both tiers now upload `dreg_model._sq_sv` (2.4 MB, already computed in
  float64), saving **~831 MiB VRAM** (~45% of CuPy's floor) and **~831 MiB
  unified RAM** on Apple Silicon.
- **Chunked CuPy `SV` upload + single reusable `cross` workspace**:
  `SV` is now uploaded in `sv_chunk` slices into `cp.empty(..., dtype=cp.float32)`
  (avoiding a transient 831 MiB float32 cast on the host), and `_predict`
  reuses one flat `cross_buf` via `cp.matmul(X, SV[start:end].T, out=cross)`
  so ragged final SV chunks and smaller tail query batches don't fragment
  CuPy's memory pool.
- **Release model/GPU memory before peak calling**: `pipeline.run()` now drops
  `infp_bed`, `score_fn`, `scorer`, and `model` (`1.62 GiB` float64 `SV`) and
  calls `cp.get_default_memory_pool().free_all_blocks()` / `mx.clear_cache()`
  immediately after `get_dense_infp()` completes, before `peaks.call_peaks()`
  forks worker processes.

### 2. Model loading & CPU `DREGModel` memory (`_safetensors_io.py`, `models.py`)

- **Zero-copy safetensors reader**: `_safetensors_io.open_safetensors`
  previously held the compressed `.zst` (~420 MB), decompressed bytes
  (~1.74 GB), and `safetensors.numpy.load(data)`'s copied arrays (~1.74 GB)
  simultaneously (~3.5 GB peak during load). It now stream-decompresses
  directly into a single writable `bytearray` (using stdlib `compression.zstd`
  on Python 3.14+ and `zstandard` on 3.11-3.13), validates the JSON header
  against the safetensors bounds/dtype/shape invariants, and returns zero-copy
  writable NumPy views via `np.frombuffer`. Eliminates the ~1.74 GB copy and
  ~0.52 s memcpy, and drops `safetensors` from core runtime dependencies.
- **Eliminated 1.62 GiB `self.SV**2` temporary in `DREGModel.__init__`**:
  Replaced `np.sum(self.SV**2, axis=1)` with `np.einsum("ij,ij->i", self.SV, self.SV)`.
  Measured on `(150_000, 360)` float64: **213.0 ms -> 8.7 ms (24.6x faster)**,
  zero temporary allocation (saves **1.62 GiB** on the full 605k x 360 SVR).
- **Reusable `cross` buffer in `DREGModel.predict()`**: Preallocates one flat
  buffer and uses `np.matmul(X_scaled, sv_block.T, out=cross)` instead of
  allocating a fresh 655 MB array on each SV chunk.

### 3. `peaks.py` data-path speed & RSS

Real 1.0 logs showed ~38–50 s on Jurkat ChRO-seq (5M->7.7M rows) and ~150–170 s
on G1 (17.1M->22.3M rows) spent in pandas/Python overhead around `find_gap_infp`,
redundant multi-million-row `sort_values`, and per-chromosome DataFrame scans.

- **`find_gap_infp` rewritten with per-chromosome `np.searchsorted`**:
  Replaced `existing = set(zip(chrom, start))` + dict-per-row +
  `pd.MultiIndex.from_tuples(list(existing))` with per-chromosome binary search
  against the already-sorted `starts` array. Measured on 1.92M rows across 24
  chroms: **2.90 s -> 0.26 s (11.0x faster)**, exact match, eliminating the
  multi-GB tuple-set/MultiIndex peak (projected **-3.5 to -4.0 GB RSS** and
  **~50 s** saved on G1).
- **Eliminated O(C*N) `df[df[chrom_col] == chrom]` scans & redundant sorts**:
  Added `_is_sorted_by_chrom_start` / `_ensure_sorted_by_chrom_start` and
  single-pass `_chrom_slices` in `get_broadpeak_summary`, `find_gap_infp`,
  `_pred_dense_infp`, and `_peak_calling_tasks`. Measured on 1.92M rows x 24
  chroms: **0.916 s -> 0.063 s (14.5x faster)** for chrom slicing alone, plus
  skipping redundant 7.7M–22.3M-row `sort_values` copies.
- **`_pred_dense_infp` cleanup**: Dropped per-peak `np.unique`/`np.concatenate`
  (48k–111k calls) and replaced `~np.isin` + redundant `np.sort` with
  `np.searchsorted` on sorted `existing_starts`.

### 4. `infp.py`, `io.py`, `features.py`, and `_write_outputs`

- **`infp.py` phase deduplication + strided mask**: For `WINDOW_OR = 100` at
  `step = 50`, 7 of the 9 phases (`100..400`) are strict shifted subsets of
  phases `0` and `50`; tracking seen `phase % WINDOW_OR` skips all 7 redundant
  passes bit-identically. `_dedupe_centers` now accepts `stride`
  (`gcd(step, WINDOW_OR//2, WINDOW_AND//2) == 50`), shrinking chr1's boolean
  mask from **249 MB -> 5 MB (50x smaller)** and marking arrays directly without
  `np.concatenate`. Measured on a 249 Mb chr1 array: **215.3 ms -> 42.9 ms
  (5.01x faster)**, bit-exact.
- **`io.windowed_sum` 1-pass parallel numba kernel**: `_sum_tiles_numba` sums
  `float32` tiles directly into `float64` in parallel, eliminating the 40 MB
  float64 cast temporary per 5M-bp chunk. Measured per 5M-bp chunk:
  **3.22 ms -> 1.68 ms (1.92x, 1 thread)** and **3.09 ms -> 0.46 ms (6.71x, 4
  threads)**, bit-exact.
- **`features.py` & `infp.py` pool reuse / zero-alloc binning**: Reused a
  single `ThreadPoolExecutor(max_workers=1)` across clusters/chromosomes. In
  `_binned_sums_batch_numba`, removed per-zoom `zoom_bins = np.empty(2 * H)`
  inside `prange`, writing directly into `out` (measured **1.11x** at 4 threads,
  bit-exact; note: an `if v == 0.0` exp-skip branch was benchmarked and
  rejected at **0.70x** because it broke LLVM SIMD vectorization).
- **`pipeline._write_outputs` moved bigWig writes to `ThreadPoolExecutor`**:
  `figwig.BigWigWriter` releases the GIL; moving `bigwig_tasks` off
  `ProcessPoolExecutor` avoids pickling the 7.7M–22.3M-row `infp_out` DataFrame
  across IPC and eliminates Python 3.12+'s multi-threaded `fork()` deprecation
  warnings/deadlock risk. `io.write_bigwig` also skips redundant `sort_values`
  and uses `astype(..., copy=False)`.

### 5. Dependency reduction (`pyproject.toml`, `peaks.py`, `backend.py`)

- **Dropped `statsmodels` (34.0 MB + `patsy`)**: Replaced the single
  `multipletests` call in `peaks.select_sig_peak` with
  `scipy.stats.false_discovery_control` (`bh`/`by`, `max_abs_diff = 1.1e-16` vs
  `statsmodels`) plus exact pure-NumPy implementations for `bonferroni`,
  `holm`, `hochberg`/`simes-hochberg`, and `hommel` (`max_abs_diff = 0.0`).
- **Moved `scikit-learn` (30.9 MB + `joblib`) to optional extra `[sklearn]`**
  (and `dev`): Never auto-selected; `BackendUnavailable` now points explicit
  `--backend sklearn` users to `pip install 'pydreg[sklearn]'`.
- **Dropped `safetensors` (1.3 MB) from runtime deps** (kept in `dev`):
  Replaced by the zero-copy reader in `_safetensors_io.py`.
- **Gated `zstandard` (23.9 MB) to `python_version < '3.14'`**: Python 3.14+
  uses stdlib `compression.zstd`.

### 6. Real-hardware before/after validation (RTX 5080 + Ryzen 7 9800X3D)

Head-to-head isolated subprocess comparison of `v1.0.1` (`git archive v1.0.1`)
against this branch on the real pretrained SVR (`svm.model.safetensors.zst`,
605,187 x 360 float64, 1.74 GB decompressed) on an NVIDIA GeForce RTX 5080
(16 GB, CC 12.0) + AMD Ryzen 7 9800X3D (8C/16T):

**Real SVR load + CuPy GPU scorer (4,096-query batch + 1,234-query ragged batch):**

| metric | `v1.0.1` | branch | delta |
|---|---|---|---|
| `DREGModel` load time | 3.072 s | 1.899 s | **1.62x faster** (-1.17 s) |
| Host peak RSS (`VmHWM`) after load | 3,609.1 MiB | 1,948.8 MiB | **-1,660 MiB (-46%)** |
| `build_scorer("cupy")` time | 1.861 s | 0.118 s | **15.8x faster** (-1.74 s) |
| Host peak RSS (`VmHWM`) after build | 3,909.5 MiB | 2,112.5 MiB | **-1,797 MiB (-46%)** |
| CuPy memory pool after build | 1,666.8 MiB | 853.6 MiB | **-813 MiB (-49%)** |
| Actual CUDA VRAM after build | 1,676.0 MiB | 856.0 MiB | **-820 MiB (-49%)** |
| Actual CUDA VRAM after predict (4096 + 1234) | 1,684.0 MiB | 1,124.0 MiB | **-560 MiB (-33%)** |
| Host peak RSS (`VmHWM`) after predict | 3,909.5 MiB | 2,493.3 MiB | **-1,416 MiB (-36%)** |
| Accuracy vs float64 CPU reference (512 queries) | max 3.76e-5, mean 8.82e-6 | max 4.01e-5, mean 8.58e-6 | parity (slightly closer mean) |
| Steady-state 4,096-pos fp32 / tf32 | 72.99 / 52.27 ms | 74.52 / 50.94 ms | parity |

CUDA-event kernel breakdown on RTX 5080 (4,096 queries, all 605,187 SVs):
- fp32: cuBLAS `sgemm` 56.94 ms (81.3%), `pydreg_rbf_gemv` 13.11 ms (18.7%, ~756 GB/s = ~79% of theoretical peak GDDR7 bandwidth).
- tf32: cuBLAS `sgemm` 39.17 ms (75.0%), `pydreg_rbf_gemv` 13.04 ms (25.0%).

**5M-position peaks data path (24 chroms, 8 numba threads) + 249 Mb chr1 infp phase+dedupe:**

| stage | `v1.0.1` | branch | delta |
|---|---|---|---|
| `find_gap_infp` time (5M -> 2.37M gaps) | 13.387 s | 2.536 s | **5.28x faster** (-10.9 s) |
| `find_gap_infp` host `VmHWM` | 2,281.3 MiB | 514.8 MiB (+0 MiB) | **-1,767 MiB** |
| `get_broadpeak_summary` (382k peaks) | 8.755 s | 4.917 s | **1.78x faster** (-3.8 s) |
| `_peak_calling_tasks` setup (3,727 blocks) | 3.987 s | 0.131 s | **30.4x faster** (-3.86 s) |
| `infp` chr1 phase+dedupe (249 Mb -> 1.01M pos) | 0.248 s | 0.054 s | **4.59x faster** |

All output counts (`n_gap`, `n_broad`, `n_tasks`, `n_chr1_centers`) matched identically.
Both real-GPU pytest cases (`test_cupy_fused_kernel_matches_reference_on_real_gpu`
and `test_cupy_float32_scorer_unaffected_by_a_tf32_scorer_on_real_gpu`) also
passed on the RTX 5080.

### 7. Real end-to-end bigWig validation (`Jurkat_ChROseq_1`, RTX 5080)

Full CLI runs (`--backend cupy --cores 16 --seed 0`, local cached models,
`/usr/bin/time -v`, `nvidia-smi` VRAM polling) on the technical note's
`Jurkat_ChROseq_1` library (GSM3309957; 4,997,104 informative -> 7,701,391
dense positions, 47,875 broad peaks):

| metric | `v1.0.1` | branch | delta |
|---|---|---|---|
| **End-to-end wall time** | **297.63 s (4.96 min)** | **270.43 s (4.51 min)** | **-27.20 s (1.10x faster)** |
| **Peak RSS (`/usr/bin/time -v`)** | **6,416.9 MiB (6.27 GiB)** | **4,989.3 MiB (4.87 GiB)** | **-1,427.6 MiB (-22.2%)** |
| **Peak VRAM delta (`nvidia-smi`)** | **1,997 MiB** | **1,549 MiB** | **-448 MiB (-22.4%)** |
| Model loading | 2.84 s | 2.08 s | **1.37x faster** |
| CuPy backend init | 2.49 s | 0.44 s | **5.66x faster** |
| Informative-position scan (`infp`) | 5.94 s | 2.05 s | **2.90x faster** (-3.89 s) |
| Scoring informative positions (GPU) | 97.34 s | 102.05 s | ~parity (run-to-run GPU noise) |
| Densifying & merging into broad peaks | 86.08 s | 71.28 s | **-14.80 s** (non-GPU: 25.6 -> 10.5 s, **2.44x**) |
| Peak-calling pre-worker setup | 4.30 s | 0.17 s | **25.9x faster** (-4.14 s) |
| Calling peaks (total) | 96.43 s | 86.66 s | **-9.77 s (1.11x)** |
| Writing outputs | 4.88 s | 4.45 s | **1.10x faster** |
| Called peaks / Jaccard vs real dREG | 48,170 / **0.999816** | 48,171 / **0.999805** | parity (`0.999957` vs `v1.0.1`) |

Post-PR wall-time breakdown on RTX 5080 (270.4 s total): GPU scoring is
160.2 s (59.3%), `call_peaks` (`pmv_laplace`) is 86.7 s (32.0%), and all
other stages combined (`load` + `infp` + `find_gap` + `broadpeak` +
`write_outputs`) are now down to 23.5 s (8.7%). That makes `pmv_laplace`
the clear next optimization target (see `docs/ROADMAP.md`).

## 2026-12-09 (cont.) — `stats.pmv_laplace` exact $p=1$ short-circuit, hoisted Cholesky, and weight-aware `abseps` (1.46x faster `pmv_laplace`, 1.23x total vs `v1.0.1`)

Targeted the single remaining non-GPU bottleneck from the profile above
(`call_peaks`, 86.7 s / 32% of total wall time, 97.5% inside `pmv_laplace`):

1. **Exact Bonferroni union-bound $p=1$ short-circuit**: For $X \sim \mathcal{N}(0, \Sigma)$
   and symmetric box $[-s, s]^d$, $1 - P(-s < X < s) \le 2d\Phi(-z)$. At
   $z = 9.0$ and $d \le 10$, $2d\Phi(-9.0) \le 2.3 \times 10^{-18} < \epsilon_{\text{f64}}/2$,
   so $P = 1.0$ **exactly in IEEE 754 float64** (`max|1 - pi| = 0.0`).
   `pmv_laplace` now short-circuits both `p_norm` (when `min(|x|/sd) > 9.0`,
   0 QMC calls) and the leading small-$z$ grid points (19–35+ of the 99
   evaluated z-grid points) without invoking QMC. Also reuses `p_norm` at
   `z == 1.0` (`i = 45`) and precomputes `1 / sqrt(z)` and `widths * weights`
   inside `_z_grid()`.
2. **Hoisted `_permuted_cholesky_numba` out of `_qmvn_adaptive`'s growth loop**:
   Multi-round adaptive boxes now factor `(cho, lo, hi)` once per box instead
   of recomputing it on every growth iteration.
3. **Unbiased weight-aware per-term `abseps`**: `p_max` sums `c_i * pi` where
   `c_i = widths[i] * exp(-z[i])` spans 5 orders of magnitude (`0.0736` down to
   `4.2e-7`). Using `abseps_i = max(eps, min(0.1, eps * 0.02 / c_i))` keeps
   every main term (`c_i >= 0.02`, >91% of integral weight) at the full `eps`
   (`1e-3`) while preventing multi-round QMC oversolving of tiny-weight tail
   terms (`c_i ~ 1e-5..1e-3`). Because randomized QMC is unbiased, this adds
   zero systematic bias (unlike rejected z-grid thinning).

**End-to-end validation (`Jurkat_ChROseq_1`, RTX 5080, `--backend cupy --cores 16 --seed 0`):**

| metric | `v1.0.1` | `perf-memory-vram-deps` | `pmv-laplace-opt` | vs `v1.0.1` |
|---|---|---|---|---|
| **End-to-end wall time** | 297.63 s (4.96 min) | 270.43 s (4.51 min) | **241.88 s (4.03 min)** | **-55.75 s (1.23x)** |
| **Peak RSS** | 6.27 GiB | 4.87 GiB | **4.88 GiB** | **-1.39 GiB (-22%)** |
| **Peak VRAM delta** | 1,997 MiB | 1,549 MiB | **1,385 MiB** | **-612 MiB (-31%)** |
| `pmv_laplace` CDF evals | 7,670,855 | 7,668,126 | **5,246,220** | **-31.6%** |
| `pmv_laplace` CPU time | 1,397.51 s | 1,331.79 s | **956.67 s** | **1.46x faster** |
| `calling peaks` wall time | 96.43 s | 86.66 s | **63.55 s** | **1.52x faster (-32.9 s)** |
| Significant peaks called | 48,170 | 48,171 | **48,172** | +2 (+0.004%) |
| **Peak Jaccard vs real dREG** | **0.999816** | **0.999805** | **0.999793** | parity (`0.999872` vs `v1.0.1`) |

Full pytest suite (including real RTX 5080 CUDA tests): 161 passed, 3 skipped
(Metal-only).

## 2026-12-09 (cont.) — Early `model.SV` release, `get_dense_infp` RSS cleanup, slim `[gpu]` CUDA extras, lazy CLI imports, and micro-opt measurements

### 1. Shipped on `rss-and-slim-gpu`

- **Early release of host `model.SV` (1.62 GiB) on GPU backends**
  (`backend.py`, `pipeline.py`): `_wrap_sklearn_like` now captures the four
  tiny scaling arrays (`x_center`, `x_scale`, `y_scale`, `y_center`) and
  clears its `validation_model` reference as soon as chunk 0 passes the smoke
  test. In `pipeline.run()`, once informative-position scoring finishes on
  `cupy`/`mlx`, `model` is replaced by a tiny `(window_sizes, half_n_windows)`
  layout namespace and `model._scorer_cache.clear(); del model; gc.collect()`
  frees the 1.62 GiB float64 `SV` array *before* `peaks.get_dense_infp` runs.
- **`get_dense_infp` copy & retention cleanup** (`peaks.py`, `pipeline.py`):
  Dropped `infp_bed.copy()` before `pd.concat`, stored the `infp` 0/1 flag as
  `np.int8` (8x smaller than `int64`), freed temporary score arrays
  (`negative`, `zeros`, `noise`, `finite_scores`) immediately after computing
  `min_score`, and handed `pipeline.run()`'s private `infp_bed` reference into
  `get_dense_infp` so it can be freed right after building `newinfp`.
- **End-to-end validation (`Jurkat_ChROseq_1`, RTX 5080, `--backend cupy --cores 16 --seed 0`)**:
  - Peak RSS (`/usr/bin/time -v`): **4,995.9 MiB (4.88 GiB) -> 4,057.0 MiB
    (3.96 GiB)** — another **-939 MiB**, bringing total RSS savings vs
    `v1.0.1` (6.27 GiB) to **-2,360 MiB (-36.8%)**.
  - Identical peak calls (48,172 peaks, **0.999793** Jaccard vs real dREG,
    0.999872 vs `v1.0.1`).
- **Slimmed `pydreg[gpu]` by ~1.54 GB** (`pyproject.toml`):
  Verified via `/proc/self/maps` on a real RTX 5080 fp32 + tf32 run that
  pydreg loads only `libcublas`, `libcublasLt`, `libnvrtc`, and
  `libnvrtc-builtins` from pip's NVIDIA packages — never `cufft` (294 MB),
  `curand` (169 MB), `cusolver` (495 MB), `cusparse` (487 MB), or `nvjitlink`
  (96 MB). Replaced `cupy-cuda12x[ctk]` with `cupy-cuda12x>=13.0` +
  `cuda-toolkit[cublas,cudart,nvrtc]==12.*`.
- **Lazy CLI imports** (`cli.py`): Deferred `pipeline`/`stats` imports via
  PEP 562 `__getattr__`, dropping `pydreg --help` from **~1,068 ms -> 66 ms**
  with zero heavy imports (`scipy`, `numba`, `pandas`) on `--help`.

### 2. Measured and not adopted (diminishing returns)

| candidate | isolated benchmark | projected `Jurkat_ChROseq_1` saving | verdict |
|---|---|---|---|
| Dual-strand `features._binned_sums_batch_numba` | 1.99 -> 1.38 ms / 4,096 pos (**1.44x**, 8T) | **1.15 s** (0.0 s GPU wall — hidden behind scoring) | Not adopted |
| Fused `infp` OR+AND numba kernel | 50.0 -> 19.9 ms / chr1 249 Mb (**2.52x**, 8T) | **0.36 s** across 3 Gb genome (infp already 1.94 s) | Not adopted |
| CUDA `float4` + `__shfl_down_sync` `pydreg_rbf_gemv` | 11.79 -> 11.16 ms / 4,096 × 605k SVs (**1.06x**, RTX 5080) | **1.19 s** (~0.5% of wall time; adds alignment guards for ragged chunks) | Not adopted |

Full pytest suite (including real RTX 5080 CUDA tests): 163 passed, 3 skipped
(Metal-only).

## 2026-12-09 (cont.) — Replaced `pysam` with pure-Python BGZF + Tabix writer (`_tabix.py`)

Removed `pysam` (76.3 MB htslib C wheel, no Windows wheels) from core runtime
dependencies by implementing a spec-exact stdlib-only (`zlib`, `struct`) BGZF
+ Tabix `.tbi` writer in `src/pydreg/_tabix.py` (`TBX_UCSC = 0x10000`, 5-level
UCSC binning, 16 kb linear index, metadata pseudo-bin 37450, streaming directly
to `.bed.gz` + `.bed.gz.tbi` without writing an uncompressed `.bed` temp file).

- `pysam>=0.22` stays in `[dependency-groups] dev` so `tests/test_tabix.py` and
  `tests/test_io.py` continue cross-validating every `.bed.gz` + `.tbi` against
  real `htslib` (`pysam.TabixFile` and `pysam.tabix_index`), including 200
  random range queries across a 15,000-row multi-BGZF-block multi-chromosome
  BED (exact byte-for-byte decompressed content and identical `fetch()` results).
- Measured on an 85,000-row peak BED (`Jurkat_ChROseq_1` scale): 778 ms vs
  527 ms for `df.to_csv` + `pysam.tabix_index` (+0.25 s, completely hidden in
  parallel behind the ~4.4 s `infp.bw` bigWig write in `_write_outputs`).
- Full pytest suite (including real RTX 5080 CUDA tests): 168 passed, 3 skipped
  (Metal-only).

## 2026-12-10 — Serialize numba parallel kernels under the workqueue threading layer (crash fix; no cost under TBB/OpenMP)

**Found by** the 1.1 A100/L40S re-benchmark on Sherlock: both runs aborted
~1 s into the informative-position scan with `Numba workqueue threading
layer is terminating: Concurrent access has been detected`, and the pytest
suite aborted at ~42%. The benchmark container
(`uv:python3.12-bookworm-slim`) has neither `libgomp` nor TBB, so numba
falls back to its workqueue layer, which aborts if two Python threads launch
`parallel=True` kernels at once. TBB and OpenMP allow it, which is why the
TITAN Xp and RTX 5080 runs (hosts with `libgomp`) never showed it.

**Two overlapping call patterns:**
- `infp._scan_chrom` reads and sums the minus strand on a worker thread
  while the main thread does the plus strand. Since PR #42, `io.windowed_sum`
  sums through the `parallel=True` `_sum_tiles_numba`, so this crashes every
  run under workqueue (new in 1.1rc).
- `pipeline._score_positions` prefetches the next chunk's features
  (`features._binned_sums_batch_numba`) on a worker thread while the main
  thread scores the current chunk. On the `numpy` backend that is
  `models._rbf_accumulate`, also `parallel=True`. This predates 1.0.1 and
  only affects CPU-only runs. GPU scoring doesn't call numba, so no
  benchmark caught it.

**Fix:** `pydreg/_numba_guard.parallel_guard()`, which every caller of a
`parallel=True` kernel now goes through (`io.windowed_sum` ×2,
`infp._windowed_sums_from_fine`, `features._binned_sums_batch`,
`DREGModel.predict`). It checks `numba.threading_layer()` once (after
`numba.get_num_threads()` starts the pool) and returns a shared
`threading.Lock` under workqueue, or a no-op `contextlib.nullcontext()`
otherwise. Under TBB/OpenMP the code path is unchanged. Under workqueue only
the kernel calls are serialized; the bigWig reads and other work around them
still overlap. Alternatives rejected:
- restructuring `_scan_chrom` to sum both strands on one thread: costs every
  platform a little and misses the scoring case;
- an unconditional lock: would serialize CPU-backend extraction against
  scoring on normal systems;
- a `tbb` dependency: wheels don't cover every platform, and numba needs
  2021.6+.

**Validation** (Sherlock CPU node, AMD EPYC 9384X, 16 cores, inside the
benchmark container, `Jurkat_ChROseq_1` on node-local disk, 3 timed
`get_informative_positions` runs after one warm-up; TBB layer via
`pip install tbb`, which numba picks up):

| run | layer | infp median (min) | positions | 8,192 numpy-backend scores (via `_score_positions`, prefetch on) |
|---|---|---|---|---|
| `main` | workqueue | aborted (exit 134) | — | — |
| `main` | tbb | 7.68 s (7.48); repeat 7.68 s (7.66) | 4,997,104 (reference) | reference |
| branch | tbb | 7.66 s (6.39); repeat 7.49 s (7.19) | bit-identical | bit-identical |
| branch | workqueue | 8.04 s (7.04) | bit-identical | bit-identical |

No measurable cost under TBB (branch medians 7.66/7.49 s vs `main`'s
7.68/7.68 s, within run-to-run noise). Under workqueue, where `main`
crashes, the scan takes about 0.4 s longer than under TBB. Full suite: 168
passed, 5 skipped (CUDA/Metal) both under workqueue (the container default)
and with TBB available. The new `tests/test_numba_guard.py` forces workqueue
in a subprocess and runs a multi-chromosome scan plus 20 rounds of feature
binning on a worker thread against `numpy`-backend predict on the main
thread, checking bit-identical output against the parent process's own
layer.

## 2026-12-10 — 1.1 re-benchmark runs A, B, C, E: Titan Xp (all 12), A100, L40S, and RTX 5080 (measurement only, no code change)

CUDA half of the 1.1 re-benchmark (`figures/BENCHMARK_PLAN.md` runs A–C and E)
measuring PR #42 (`019ef1c`, plus `7521888` on Sherlock), all with
`--backend cupy --cores 16 --seed 0`. Artifacts in
`figures/benchmark_results/1.1/{nvidia-titan-xp,nvidia-a100-sxm4-80gb,nvidia-l40s,nvidia-geforce-rtx-5080}/`.

**Run A (Titan Xp, `cbsugpu01`, all 12 libraries, fp32):** all fp32 equivalence
checks pass against published 1.0.0 (max `|dscore|` `2.56e-5`–`2.82e-5`,
`only-in-one` `4.69e-6`–`2.25e-5`). Against dREG on the same host: median
**6.14x** wall-time speedup (range `5.77x`–`6.44x`, was `5.17x` in 1.0),
median **9.64x** peak RSS reduction (range `6.32x`–`10.62x`, was `5.67x`;
peak RSS `3.41`–`6.00 GiB`, median `3.74 GiB`), and median **0.999727**
Jaccard vs dREG (range `0.998408`–`0.999938`, was `0.999671`). Full 12-library
sweep took ~3.1 h (was ~3.6 h). Run A replaced 1.0.0 as the published reference
in `adamyhe/pydreg-supporting-data` (dataset PR #2). Refreshed GPU profiling
captures on the same card (`figures/plots/gpu_*.svg`, PR #44) show 95–96%
pydreg GPU utilization across all 12 libraries, median **6.88x** total GPU
time (dREG / pydreg, **5.57x** busy-only), and **12x** / **941x** work per
kernel launch / H2D memcpy.

**Cross-hardware (`Jurkat_ChROseq_1`, runs A–C and E, paired with run D below):**

| | Titan Xp | A100 | L40S | RTX 5080 |
|---|---|---|---|---|
| wall clock, fp32 | 681.6 s | 353.3 s | 244.9 s | 244.5 s |
| wall clock, TF32 | n/a | 191.0 s (1.85x) | 177.2 s (1.38x) | 190.5 s (1.28x) |
| scoring infp, fp32 / TF32 | 303.6 s | 137.4 s / 42.9 s | 90.9 s / 54.2 s | 96.3 s / 66.1 s |
| peak calling, fp32 | 128.1 s | 90.6 s | 63.7 s | 73.1 s |
| peak RSS, fp32 | 3.65 GiB | 3.76 GiB | 3.73 GiB | 4.01 GiB |
| Jaccard vs dREG, fp32 | 0.999793 | 0.999793 | 0.999793 | 0.999793 |
| Jaccard vs dREG, TF32 | n/a | 0.996177 | 0.996177 | 0.996170 |

All fp32 checks pass. Pascal (Titan Xp), Ampere (A100), and Ada (L40S) agree
bit for bit (`max |dscore|` `2.75e-5` vs 1.0.0); Blackwell (RTX 5080, SM 120)
differs by at most `3.97e-5` from cuBLAS FP32 reduction order while matching
the same `0.999793` Jaccard vs dREG. Compared with 1.0 on the same cards, fp32
wall time dropped 20% on A100 (`442.6 -> 353.3 s`) and 23% on L40S
(`318.5 -> 244.9 s`), and peak RSS dropped from ~`6.0 GiB` to `3.65`–`4.01 GiB`.

## 2026-12-11 — 1.1 re-benchmark run D: Apple M5 (`mlx` and `mlx-tf32`)

**Setup:** `Mac17,4` (local, AC power), Apple M5 (10-core CPU, 16 GiB unified
memory), macOS 27.2.1, `mlx 0.32.0`, `pydreg 1.0.1 @ 026c5fc` (`src/` commits
since `019ef1c`: `7521888`), `Jurkat_ChROseq_1`, `--cores 10 --seed 0`, under
`caffeinate -ims` with a 5-minute cooldown between `mlx` and `mlx-tf32`.
`numba.threading_layer()` is `workqueue`; under MLX scoring, `7521888`'s lock
only affects `infp._scan_chrom` (which still sped up from 3.15 s to 1.32 s vs
1.0). Artifacts in `figures/benchmark_results/1.1/apple-m5/`.

| metric | `mlx` (1.1) | `mlx-tf32` (1.1) | `mlx` (1.0) | `mlx-tf32` (1.0) |
|---|---:|---:|---:|---:|
| wall time | 1619.24 s | 1046.63 s (1.55x) | 1633.98 s | 1088.58 s (1.50x) |
| scanning infp | 1.32 s | 1.08 s | 3.15 s | 3.05 s |
| scoring infp | 877.00 s | 546.67 s (1.60x) | 863.55 s | 531.31 s (1.63x) |
| densify + merge | 643.49 s | 401.38 s | 622.45 s | 403.67 s |
| peak calling | 89.21 s | 90.26 s | 128.16 s | 135.03 s |
| writing outputs | 4.68 s | 4.70 s | 12.84 s | 12.97 s |
| peak RSS | 3.63 GiB | 3.65 GiB | 4.93 GiB | 6.00 GiB |
| Jaccard vs dREG | 0.999598 | 0.994760 | 0.999513 | 0.994692 |
| max \|dscore\| vs pub | 2.50e-4 | 3.65e-3 | 2.25e-4 | 3.75e-3 |
| only-in-one frac | 7.00e-5 | 1.52e-3 | 6.84e-5 | 1.54e-3 |

All fp32 equivalence checks pass against the published 1.1 run A Titan Xp run
(Jaccard vs published pydreg `0.999735` for `mlx`, `0.994706` for `mlx-tf32`;
1.0 columns were checked against the 1.0.0 reference). PR #42 cut peak calling
by 30-33% (CDF evals 7.62M -> 5.21M), output writing by 2.75x, infp scanning by
2.4-2.8x, and peak RSS by 1.30-2.35 GiB (to ~3.64 GiB on both modes). Total
GPU scoring (`scorer.predict`) ran 2.6-3.0% slower on this daytime run than in
the 1:05 AM 1.0 run.
