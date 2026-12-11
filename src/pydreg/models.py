"""The two pretrained dREG models: the per-position SVR scorer (DREGModel)
and the peak-shape random forest used only during peak calling to decide
whether adjacent local maxima merge or split (DREGPeakSplitForest).

Both load from a single .safetensors[.zst] file, or (via from_pretrained())
directly from the `adamyhe/dREG` Hugging Face repo. Ported from
scripts/dreg_model.py and scripts/dreg_rf_model.py — see those files'
original docstrings (preserved below) for the full validation history and,
if you're re-running the R export tooling, their own loose-.bin-directory
loading support (kept there for one-time R-export sanity checks, not
carried over here since nothing in the installed package ever produces or
needs that intermediate format).

DREGModel is an RBF epsilon-SVR dual sum:
    y_scaled = sum_i coefs[i] * exp(-gamma * ||x_scaled - SV[i]||^2) - rho
    y = y_scaled * y_scale + y_center
with x_scaled = (x_raw - x_center) / x_scale. It is trivial to batch on any
array framework (NumPy, PyTorch, CuPy) without depending on the internals of
any particular SVM library.

On scikit-learn:
- scikit-learn's SVR *can* be made to predict with these weights, but only by
  writing to its private, undocumented libsvm-facing attributes
  (support_vectors_, _dual_coef_, _intercept_, _n_support, ...) and skipping
  .fit() entirely -- see `to_sklearn_svr()` below. Verified to match
  DREGModel.predict()'s NumPy math to ~1e-9 (sklearn 1.8.0). One gotcha:
  `_n_support` must have shape (2,) even for regression, or libsvm's C code
  segfaults. See pydreg/backend.py for the tiered dispatch (the "sklearn"
  backend, and the smoke-test cross-check both other backends use) that
  relies on this.

  (This project used to also feed the same sklearn SVR object into
  `cuml.svm.SVR.from_sklearn()` for a "cuml" GPU tier -- dropped after
  real-hardware testing found it silently wrong on GPUs below compute
  capability 7.0, with no safe way to work around cuML's own hardcoded
  float64 dtype either; see docs/PERF_LOG.md. The "cupy" tier that replaced
  it doesn't go through sklearn at all -- it evaluates this same dual-sum
  formula directly on a CuPy array, see _build_cupy_predict_fn in
  backend.py.)

DREGPeakSplitForest is a small `randomForest` R package regression forest
(500 trees, <=153 nodes each, 10 continuous peak-shape features), used only
in the final peak-calling stage (see pydreg/rfsplit.py) to decide whether two
adjacent local maxima in a broad peak should be merged or split. It runs on a
handful of candidate peak splits per genome, not per genomic position, so
there is no GPU case to make here -- plain NumPy tree traversal is more
than fast enough. The traversal is taken directly from this package's actual
C source (src/regTree.c, predictRegTree()):

    k = 0
    while nodestatus[k] != -1:          # -1 == NODE_TERMINAL
        m = bestvar[k] - 1              # bestvar is 1-indexed
        k = leftDaughter[k] - 1 if x[m] <= xbestsplit[k] else rightDaughter[k] - 1
    leaf value = nodepred[k]

averaged over all trees. All 10 predictors in this model are continuous
(ncat == 1 everywhere), so the categorical/bit-packed split branch of
predictRegTree() is not needed and isn't implemented here.

Caveat carried over from the original port: the RF traversal was validated
by reading the shipped C source and by internal consistency checks
(tree-array invariants, output range), not by comparing against a live R
predict() call -- the R toolchain available during porting couldn't compile
the `randomForest` package (unrelated broken linker). Low risk given the
algorithm is unambiguous and taken verbatim from source, but worth a real
cross-check if that matters for your use case.
"""

import json
import math

import numba
import numpy as np

from ._numba_guard import parallel_guard
from ._safetensors_io import open_safetensors

HF_REPO_ID = "adamyhe/pydreg"
HF_MODEL_FILENAME = "svm.model.safetensors.zst"
HF_RF_MODEL_FILENAME = "rf.model.safetensors.zst"
DEFAULT_REPO_ID = HF_REPO_ID


def _cached_or_download(repo_id, filename, **hf_kwargs):
    from huggingface_hub import hf_hub_download, try_to_load_from_cache

    cached = try_to_load_from_cache(repo_id=repo_id, filename=filename)
    if isinstance(cached, str):
        return cached
    return hf_hub_download(repo_id=repo_id, filename=filename, **hf_kwargs)


@numba.njit(cache=True)
def _forest_predict(
    nodestatus, bestvar, left_daughter, right_daughter, xbestsplit, nodepred, X
):
    """JIT-compiled literal translation of src/regTree.c's predictRegTree(),
    looped over trees x queries x node-depth in compiled code -- see
    DREGPeakSplitForest's module docstring. Called with tiny X (a handful of
    rows) many times per broad peak across thousands of broad peaks, so
    Python/NumPy per-call dispatch overhead (not FLOPs) is what this removes;
    a plain Python loop over trees is no faster to JIT-vectorize across
    (500 trees, small X) than to compile as nested loops directly."""
    n_trees, _ = nodestatus.shape
    n_queries = X.shape[0]
    out = np.zeros(n_queries)
    for q in range(n_queries):
        total = 0.0
        for t in range(n_trees):
            k = 0
            while nodestatus[t, k] != -1:
                m = bestvar[t, k] - 1
                if X[q, m] <= xbestsplit[t, k]:
                    k = left_daughter[t, k] - 1
                else:
                    k = right_daughter[t, k] - 1
            total += nodepred[t, k]
        out[q] = total / n_trees
    return out


@numba.njit(cache=True, parallel=True)
def _rbf_accumulate(cross, sq_x, sq_sv_block, gamma, coefs_block, y_scaled):
    """Fuses DREGModel.predict's per-chunk `sqdist = sq_x + sq_sv - 2*cross`
    / `exp(-gamma*sqdist)` / `K @ coefs_block` into one pass, parallelized
    over queries via numba.prange -- the CPU-tier counterpart to
    backend.py's `_build_cupy_predict_fn` and `_build_mlx_predict_fn`, whose
    fused RawKernel / mx.fast.metal_kernel do the same elementwise-plus-
    reduction in one pass. Measured directly
    (not assumed) that this glue step, not either GEMM, was the actual
    bottleneck: on a real 605,187 SV x 360 feature model, it was ~70% of
    predict()'s wall time and ran at ~1.1x CPU/wall ratio on a 10-core
    machine -- i.e. effectively one core, since plain NumPy ufuncs don't
    parallelize across cores on their own. This also avoids ever
    materializing the separate `sqdist`/`K` arrays (each
    (n_queries, n_sv_block)-shaped, easily hundreds of MB at real batch/SV-
    chunk sizes) -- reduced memory traffic on top of the threading win,
    the same principle behind the GPU tiers' fusion.

    Mutates y_scaled in place (`+=` per query): safe under prange because
    every query index is written by exactly one thread within a single
    call, and separate calls (one per SV chunk) happen sequentially in
    DREGModel.predict's Python loop, never concurrently with each other.

    Not expected to be bit-identical to the NumPy formula it replaces --
    numba's `math.exp` isn't guaranteed bit-identical to NumPy's `np.exp`
    ufunc (same ~1e-12-level difference already documented and accepted
    for the infp/features numba kernels), and the summation order differs
    from a BLAS GEMV's internal reduction order regardless. Verified
    directly against the real pretrained model: max abs diff ~1e-12,
    negligible next to this model's own float32 training precision
    ceiling (see this module's docstring) and light-years from anything
    that could change a peak call."""
    n_queries, n_sv_block = cross.shape
    for q in numba.prange(n_queries):
        total = 0.0
        sqx = sq_x[q]
        for j in range(n_sv_block):
            d = sqx + sq_sv_block[j] - 2.0 * cross[q, j]
            total += math.exp(-gamma * d) * coefs_block[j]
        y_scaled[q] += total


class DREGModel:
    def __init__(self, model_path):
        """model_path: a single .safetensors or .safetensors.zst file."""
        with open_safetensors(model_path) as f:
            meta = {
                k: json.loads(v) if v[:1] in "[{" else v
                for k, v in f.metadata().items()
            }
            self.SV = f.get_tensor("support_vectors")
            self.coefs = f.get_tensor("dual_coef")
            self.x_center = f.get_tensor("x_center")
            self.x_scale = f.get_tensor("x_scale")

        self.n_sv = int(meta["n_sv"])
        self.n_features = int(meta["n_features"])
        self.gamma = float(meta["gamma"])
        self.rho = float(meta["rho"])
        self.y_center = float(meta["y_center"])
        self.y_scale = float(meta["y_scale"])
        # The genomic_data_model feature layout this SVR was trained against
        # (see pydreg.features) -- a model is only meaningful relative to the
        # exact feature layout it was trained on, so this travels with it.
        self.window_sizes = np.array(meta["gdm_window_sizes"], dtype=int)
        self.half_n_windows = np.array(meta["gdm_half_nWindows"], dtype=int)
        self._sq_sv = np.einsum("ij,ij->i", self.SV, self.SV)
        self._scorer_cache = {}

    @classmethod
    def from_pretrained(
        cls, repo_id=DEFAULT_REPO_ID, filename=HF_MODEL_FILENAME, **hf_kwargs
    ):
        path = _cached_or_download(repo_id, filename, **hf_kwargs)
        return cls(path)

    def predict(self, X_raw, chunk=20_000):
        """X_raw: (n_queries, n_features) in the original (unscaled) feature
        space produced by dREG's genomic_data_model feature extraction.
        Returns dREG scores in their native (~[0, 1]) range.

        Each chunk's GEMM (`X_scaled @ sv_block.T`) stays a plain NumPy/BLAS
        call -- already reasonably well parallelized by whatever BLAS NumPy
        is linked against, and not the actual bottleneck (see
        _rbf_accumulate's docstring for the real profile). The elementwise
        RBF-kernel-and-reduce step between the two GEMMs is fused and
        parallelized via _rbf_accumulate instead of separate NumPy
        `sqdist`/`np.exp`/`K @ coefs` calls, which measured as ~70% of this
        function's wall time running on effectively one core."""
        X_scaled = (X_raw - self.x_center) / self.x_scale
        sq_x = np.einsum("ij,ij->i", X_scaled, X_scaled)

        n_queries = X_scaled.shape[0]
        y_scaled = np.zeros(n_queries)
        if n_queries > 0 and self.n_sv > 0:
            max_block = min(chunk, self.n_sv)
            cross_flat = np.empty(n_queries * max_block, dtype=np.float64)
            for start in range(0, self.n_sv, chunk):
                end = min(start + chunk, self.n_sv)
                width = end - start
                sv_block = self.SV[start:end]
                cross = cross_flat[: n_queries * width].reshape(n_queries, width)
                np.matmul(X_scaled, sv_block.T, out=cross)
                with parallel_guard():
                    _rbf_accumulate(
                        cross,
                        sq_x,
                        self._sq_sv[start:end],
                        self.gamma,
                        self.coefs[start:end],
                        y_scaled,
                    )
        y_scaled -= self.rho

        return y_scaled * self.y_scale + self.y_center


def to_sklearn_svr(model):
    """Builds a real sklearn.svm.SVR whose .predict() reproduces
    DREGModel.predict()'s NumPy math to ~1e-9 (verified on sklearn 1.8.0).

    version of the same weights -- see pydreg/backend.py and the module
    docstring above."""
    from sklearn.svm import SVR as SkSVR

    svr = SkSVR(kernel="rbf", gamma=model.gamma, epsilon=0.1)
    # A tiny dummy fit lets sklearn allocate every internal (libsvm-facing)
    # attribute in the right shape/dtype; we overwrite them immediately
    # after with the real pretrained weights.
    svr.fit(model.SV[:2], np.array([0.0, 1.0]))

    svr.support_vectors_ = model.SV
    svr.dual_coef_ = svr._dual_coef_ = model.coefs.reshape(1, -1)
    svr.support_ = np.arange(model.n_sv, dtype=np.int32)
    # NB: shape must be (2,) even for regression, or libsvm's C code segfaults.
    svr._n_support = np.array([model.n_sv, model.n_sv], dtype=np.int32)
    svr.intercept_ = svr._intercept_ = np.array([-model.rho])
    svr._gamma = model.gamma
    return svr


class DREGPeakSplitForest:
    def __init__(self, model_path):
        """model_path: a single .safetensors or .safetensors.zst file."""
        with open_safetensors(model_path) as f:
            meta = {
                k: json.loads(v) if v[:1] in "[{" else v
                for k, v in f.metadata().items()
            }
            self.nodestatus = f.get_tensor("nodestatus")
            self.bestvar = f.get_tensor("bestvar")
            self.left_daughter = f.get_tensor("left_daughter")
            self.right_daughter = f.get_tensor("right_daughter")
            self.xbestsplit = f.get_tensor("xbestsplit")
            self.nodepred = f.get_tensor("nodepred")

        self.n_trees = int(meta["n_trees"])
        self.n_nodes = int(meta["n_nodes"])
        self.n_features = int(meta["n_features"])
        self.feature_names = meta["feature_names"]

    @classmethod
    def from_pretrained(
        cls, repo_id=DEFAULT_REPO_ID, filename=HF_RF_MODEL_FILENAME, **hf_kwargs
    ):
        path = _cached_or_download(repo_id, filename, **hf_kwargs)
        return cls(path)

    def predict(self, X):
        """X: (n_queries, n_features), columns ordered as self.feature_names
        (dist, r1, r2, y1, y2, maxy, d1, d2, d3, dr). Returns the forest's
        mean leaf value per query (compared against 0.5 by pydreg.rfsplit's
        split_peak() to decide merge vs. split)."""
        X = np.asarray(X, dtype=np.float64)
        return _forest_predict(
            self.nodestatus,
            self.bestvar,
            self.left_daughter,
            self.right_daughter,
            self.xbestsplit,
            self.nodepred,
            X,
        )
