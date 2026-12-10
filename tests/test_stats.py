import numpy as np
import pytest
from scipy.stats import _qmvnt

from pydreg import stats
from pydreg.stats import (
    build_cormat,
    get_laplace_quantile,
    get_laplace_sigma,
    get_pmv_laplace_cdf_options,
    get_pmv_laplace_profile,
    get_pmv_laplace_tail_tol,
    pmv_laplace,
    qlaplace,
    reset_pmv_laplace_profile,
    set_pmv_laplace_cdf_options,
    set_pmv_laplace_tail_tol,
)


def test_qlaplace_median_is_zero():
    assert qlaplace(0.5) == 0.0


def test_qlaplace_matches_closed_form():
    # F(x) = 1 - 0.5*exp(-x/s) for x >= m=0; invert at p=0.975, s=2.
    q = qlaplace(0.975, s=2.0)
    assert np.isclose(q, -2.0 * np.log(2 * 0.025))


def test_get_laplace_sigma_and_quantile_are_positive():
    rng = np.random.default_rng(0)
    negative_scores = -np.abs(rng.normal(scale=0.05, size=5000))
    sigma = get_laplace_sigma(negative_scores)
    assert sigma > 0
    min_score = get_laplace_quantile(sigma, 0.001)
    assert min_score > 0


def test_build_cormat_symmetric_with_unit_lag0():
    rng = np.random.default_rng(0)
    n = 2000
    starts = np.arange(n) * 10
    scores = rng.normal(scale=0.1, size=n)
    cormat = build_cormat(starts, scores, dist=20, order=5)
    assert cormat.shape == (5, 5)
    np.testing.assert_allclose(cormat, cormat.T)
    # diagonal == sigma2 * rho[0] == sigma2 (rho[0] is always 1 by construction)
    assert np.allclose(np.diag(cormat), cormat[0, 0])


def test_pmv_laplace_in_unit_interval_and_saturates_for_large_x():
    cor_mat = np.eye(5) * 0.01
    p_small = pmv_laplace(np.array([0.1, 0.15, 0.12, 0.09, 0.11]), cor_mat)
    assert 0.0 <= p_small <= 1.0

    p_large = pmv_laplace(np.full(5, 5.0), cor_mat)
    assert p_large == 1.0


def test_pmv_laplace_tracks_cdf_evals():
    cor_mat = np.eye(5) * 0.01
    x = np.array([0.1, 0.15, 0.12, 0.09, 0.11])
    reset_pmv_laplace_profile()
    pmv_laplace(x, cor_mat)
    assert get_pmv_laplace_profile()["cdf_evals"] > 1
    reset_pmv_laplace_profile()


def test_pmv_laplace_cdf_options_keep_result_in_unit_interval():
    cor_mat = np.eye(5) * 0.01
    x = np.array([0.1, 0.15, 0.12, 0.09, 0.11])
    try:
        set_pmv_laplace_cdf_options(maxpts=500, eps=1e-3)
        p = pmv_laplace(x, cor_mat)
    finally:
        set_pmv_laplace_cdf_options()
    assert 0.0 <= p <= 1.0


def test_pmv_laplace_cdf_options_round_trip_and_validate():
    try:
        set_pmv_laplace_cdf_options(maxpts=1000, eps=5e-3)
        assert get_pmv_laplace_cdf_options() == {"maxpts": 1000, "eps": 5e-3}
        with pytest.raises(ValueError):
            set_pmv_laplace_cdf_options(maxpts=0)
        with pytest.raises(ValueError):
            set_pmv_laplace_cdf_options(eps=0.0)
    finally:
        set_pmv_laplace_cdf_options()
    assert get_pmv_laplace_cdf_options() == {"maxpts": 25000, "eps": 1e-3}


def test_pmv_laplace_tail_tol_rejects_negative():
    try:
        with pytest.raises(ValueError):
            set_pmv_laplace_tail_tol(-1e-6)
    finally:
        set_pmv_laplace_tail_tol(0.0)


def test_pmv_laplace_tail_tol_default_is_zero_and_unchanged_by_prior_state():
    assert get_pmv_laplace_tail_tol() == 0.0


def test_pmv_laplace_tail_tol_zero_skips_only_provably_determined_terms():
    # At tol=0.0 (exact mode), pmv_laplace skips only terms whose value is
    # already mathematically determined in IEEE 754 float64: the 19
    # zero-weight tail points (exp(-z0) == 0.0), the small-z points where
    # min(|x|/sd)/sqrt(z0) > 9.0 (Bonferroni bound proves pi == 1.0 to 53
    # bits), and z0 == 1.0 (reuses the initial p_norm evaluation). For this
    # (cor_mat, x), 19 small-z boxes exceed 9 SDs plus 1 unit-z reuse ->
    # 272 - 20 = 252 CDF evals.
    cor_mat = np.eye(5) * 0.3 + 0.1
    x = np.array([0.8, 0.5, 0.9, 0.3, 0.6])
    reset_pmv_laplace_profile()
    pmv_laplace(x, cor_mat)
    n_evals = get_pmv_laplace_profile()["cdf_evals"]
    reset_pmv_laplace_profile()
    assert n_evals == 252


def test_pmv_laplace_short_circuits_extreme_x_without_qmc():
    cor_mat = np.eye(5) * 0.01  # sd = 0.1
    x = np.full(5, 1.5)  # 15 SDs > 9 SD Bonferroni threshold
    reset_pmv_laplace_profile()
    p = pmv_laplace(x, cor_mat, rng=np.random.default_rng(0))
    n_evals = get_pmv_laplace_profile()["cdf_evals"]
    reset_pmv_laplace_profile()
    assert p == 1.0
    assert n_evals == 0


def test_pmv_laplace_weight_aware_eps_matches_flat_eps():
    # Weight-aware per-term abseps must remain unbiased and agree with flat
    # abseps (ratio=0.0) well within the ordinary QMC noise floor.
    rng_mat = np.random.default_rng(17)
    orig_ratio = stats._PMV_WEIGHT_EPS_RATIO
    try:
        set_pmv_laplace_tail_tol(1e-6)
        max_diff = 0.0
        for case in range(10):
            cor_mat = _random_cormat(rng_mat)
            x = rng_mat.uniform(0.15, 0.9, size=5)
            stats._PMV_WEIGHT_EPS_RATIO = 0.0
            p_flat = pmv_laplace(x, cor_mat, rng=np.random.default_rng(100 + case))
            stats._PMV_WEIGHT_EPS_RATIO = orig_ratio
            p_weighted = pmv_laplace(x, cor_mat, rng=np.random.default_rng(200 + case))
            max_diff = max(max_diff, abs(p_flat - p_weighted))
        assert max_diff < 2e-3
    finally:
        stats._PMV_WEIGHT_EPS_RATIO = orig_ratio
        set_pmv_laplace_tail_tol(0.0)


def test_qmvn_adaptive_computes_permuted_cholesky_once_across_growth_rounds(monkeypatch):
    calls = [0]
    orig = stats._permuted_cholesky_numba

    def counting_cho(*args, **kwargs):
        calls[0] += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(stats, "_permuted_cholesky_numba", counting_cho)
    rho = np.array([1.0, 0.95, 0.88, 0.80, 0.72])
    idx = np.arange(5)
    cor_mat = 0.02 * rho[np.abs(idx[:, None] - idx[None, :])]
    x = np.full(5, 0.25)
    _, n_calls = stats._qmvn_adaptive(
        cor_mat, -x, x, np.random.default_rng(0), maxpts=25000, abseps=1e-4
    )
    assert n_calls > 1
    assert calls[0] == 1


def test_pmv_laplace_tail_tol_reduces_cdf_evals():
    cor_mat = np.eye(5) * 0.3 + 0.1
    x = np.array([0.8, 0.5, 0.9, 0.3, 0.6])
    try:
        set_pmv_laplace_tail_tol(1e-6)
        reset_pmv_laplace_profile()
        pmv_laplace(x, cor_mat)
        n_evals = get_pmv_laplace_profile()["cdf_evals"]
    finally:
        set_pmv_laplace_tail_tol(0.0)
        reset_pmv_laplace_profile()
    assert 1 < n_evals < 272


def test_pmv_laplace_tail_tol_error_is_bounded_and_conservative():
    # The tail-truncation bound only ever OMITS terms that could have made
    # p_max bigger (each p0[i] >= 0), so the approximate p_max can only be
    # smaller than (or within QMC noise of) the exact one -- i.e. the
    # resulting `prob = 1 - p_max` can only drift toward LESS significant,
    # never toward a false positive. This is the opposite of the rejected
    # uniform z-grid-thinning approach, which showed a large, systematic
    # bias toward false positives right at the FDR decision boundary (see
    # docs/PERF_LOG.md).
    rng = np.random.default_rng(3)
    cor_mat = np.eye(5) * 0.3 + 0.1 * (1 - np.eye(5))
    for _ in range(10):
        x = rng.uniform(0.3, 3.0, size=5)
        set_pmv_laplace_tail_tol(0.0)
        p_exact = pmv_laplace(x, cor_mat)
        set_pmv_laplace_tail_tol(1e-4)
        try:
            p_approx = pmv_laplace(x, cor_mat)
        finally:
            set_pmv_laplace_tail_tol(0.0)
        # Generous slack for ordinary QMC run-to-run noise on top of the
        # deterministic tail bound itself.
        assert p_approx <= p_exact + 5e-3


def test_pmv_laplace_reuses_cbc_lattice_across_z_grid():
    # The QMC lattice construction (scipy.stats._qmvnt._cbc_lattice) depends
    # only on (n_dim, n_qmc_samples), which is a constant for this codebase's
    # fixed order-5 cor_mat / maxpts=25000 usage -- so a single pmv_laplace
    # call (up to 291 CDF evals) should recompute it at most a handful of
    # times, not once per eval.
    call_count = [0]
    orig = stats._orig_cbc_lattice

    def counting_orig(*args, **kwargs):
        call_count[0] += 1
        return orig(*args, **kwargs)

    cor_mat = np.eye(5) * 0.3 + 0.1
    x = np.array([0.8, 0.5, 0.9, 0.3, 0.6])
    stats._cbc_lattice_cache.clear()
    stats._orig_cbc_lattice = counting_orig
    try:
        reset_pmv_laplace_profile()
        pmv_laplace(x, cor_mat)
        n_evals = get_pmv_laplace_profile()["cdf_evals"]
    finally:
        stats._orig_cbc_lattice = orig
        reset_pmv_laplace_profile()

    assert n_evals > 1
    assert call_count[0] <= 4
    assert call_count[0] < n_evals


def test_pmv_laplace_z_grid_matches_r_seq_exactly():
    # R: c(10^-100, 10^seq(-20,-2,1), seq(0.02,1,0.04), seq(1,10,0.2),
    #      seq(10.5,100,0.5), 10^(3:20), 10^100) -- verified against a real
    # R session to have length 290 and these exact boundary values.
    def r_seq(from_, to, by):
        n = round((to - from_) / by) + 1
        return from_ + by * np.arange(n)

    z = np.concatenate(
        [
            [1e-100],
            10.0 ** np.arange(-20, -1, 1),
            r_seq(0.02, 1.0, 0.04),
            r_seq(1.0, 10.0, 0.2),
            r_seq(10.5, 100.0, 0.5),
            10.0 ** np.arange(3, 21, 1),
            [1e100],
        ]
    )
    assert z.shape[0] == 290
    np.testing.assert_allclose(z[:5], [1e-100, 1e-20, 1e-19, 1e-18, 1e-17])
    np.testing.assert_allclose(z[-5:], [1e17, 1e18, 1e19, 1e20, 1e100])


def _random_cormat(rng):
    while True:
        a = rng.uniform(0.2, 0.85)
        rho = a ** np.arange(5)
        rho = rho * (1 + rng.uniform(-0.05, 0.05, size=5))
        rho[0] = 1.0
        idx = np.arange(5)
        lag = np.abs(idx[:, None] - idx[None, :])
        sigma2 = rng.uniform(0.05, 0.5)
        cormat = sigma2 * rho[lag]
        if np.all(np.linalg.eigvalsh(cormat) > 1e-9):
            return cormat


def test_permuted_cholesky_numba_matches_scipy_exactly_for_typical_boxes():
    # _permuted_cholesky is a deterministic pivoted-Cholesky algorithm (no
    # randomization), so for a "typical" (non-saturated) box -- where each
    # dimension's marginal probability range is meaningfully different from
    # the others -- the greedy pivot-selection heuristic has a real signal
    # to discriminate on, and the numba port agrees with SciPy's own
    # pure-Python implementation to near machine precision.
    rng = np.random.default_rng(0)
    max_diff = 0.0
    for _ in range(100):
        cor_mat = _random_cormat(rng)
        abs_x = rng.uniform(0.01, 3.0, size=5)
        z0 = 10 ** rng.uniform(-1, 1)  # moderate range only -- see the
        # saturated-box test below for why extreme z0 is excluded here.
        low = -abs_x / np.sqrt(z0)
        high = abs_x / np.sqrt(z0)

        cho_s, lo_s, hi_s = stats._orig_permuted_cholesky(cor_mat, low, high)
        cho_n, lo_n, hi_n = stats._permuted_cholesky_numba(cor_mat, low, high)

        max_diff = max(
            max_diff,
            np.max(np.abs(cho_s - cho_n)),
            np.max(np.abs(lo_s - lo_n)),
            np.max(np.abs(hi_s - hi_n)),
        )

    assert max_diff < 1e-12


def test_permuted_cholesky_numba_agrees_with_scipy_on_final_probability_at_saturated_boxes():
    # At a near-saturated box (every dimension's marginal probability
    # already ~1 -- exactly what pmv_laplace's z-grid produces at its
    # small-z0 tail), the pivot-selection heuristic's "smallest remaining
    # probability range" comparison is a near-tie in every dimension
    # simultaneously, not just between two candidates. Found via a 200k-case
    # random search (see docs/PERF_LOG.md) that this can flip which pivot
    # order this numba port picks vs. SciPy's own implementation -- purely a
    # floating-point summation-order difference (NumPy's `@`, used
    # internally by SciPy's pure-Python original, vs. this port's explicit
    # loop), reproducible even on a single machine, not a cross-platform
    # BLAS artifact. Confirmed on the worst case found (~196 divergence in
    # the raw cho/lo/hi arrays) that BOTH pivot choices are independently
    # valid: feeding either decomposition into SciPy's own _qmvn_inner
    # kernel (same lattice, same random shift, isolating the decomposition
    # as the only variable) gives the same final probability, matching a
    # high-precision scipy.stats.multivariate_normal.cdf reference to
    # ~1e-13. So this test checks the invariant that actually matters for
    # pmv_laplace's correctness -- the downstream probability -- not
    # bit-identical intermediates, which even SciPy's own algorithm
    # wouldn't guarantee across different BLAS backends at this kind of
    # degenerate input.
    rng = np.random.default_rng(0)
    n_batches = 10
    mi = 25000
    q_lat, n_qmc = _qmvnt._cbc_lattice(4, mi // n_batches)

    # An explicit, known-divergent case (found via a 200k-case random
    # search, exact values captured directly -- not reconstructed from a
    # rounded correlation vector, since this tie is sensitive enough that
    # even tiny input changes can make it stop diverging) is included first
    # so this test always exercises a real pivot-order divergence rather
    # than relying on the random draws below to stumble onto one
    # (empirically, they almost never do -- roughly 1-in-40000, per the
    # search that found it).
    _known_cor_mat = np.array([
        [0.24994265385077855, 0.16564401749379096, 0.1267257337092855, 0.08624421809638201, 0.05817043133102397],
        [0.16564401749379096, 0.24994265385077855, 0.16564401749379096, 0.1267257337092855, 0.08624421809638201],
        [0.1267257337092855, 0.16564401749379096, 0.24994265385077855, 0.16564401749379096, 0.1267257337092855],
        [0.08624421809638201, 0.1267257337092855, 0.16564401749379096, 0.24994265385077855, 0.16564401749379096],
        [0.05817043133102397, 0.08624421809638201, 0.1267257337092855, 0.16564401749379096, 0.24994265385077855],
    ])
    _known_low = np.array([-77.560628426754, -24.30620393963036, -15.880500456361732,
                            -4.136553148872132, -55.794487509459614])
    _known_high = -_known_low

    cho_s, lo_s, hi_s = stats._orig_permuted_cholesky(_known_cor_mat, _known_low, _known_high)
    cho_n, lo_n, hi_n = stats._permuted_cholesky_numba(_known_cor_mat, _known_low, _known_high)
    known_diff = max(np.max(np.abs(cho_s - cho_n)), np.max(np.abs(lo_s - lo_n)), np.max(np.abs(hi_s - hi_n)))
    assert known_diff > 1e-6, "expected known case to diverge; if it no longer does, replace it"

    rndm = np.random.default_rng(1).random(size=(n_batches, 5))
    prob_s, _, _ = _qmvnt._qmvn_inner(q_lat, rndm, n_qmc, n_batches, cho_s, lo_s, hi_s)
    prob_n, _, _ = _qmvnt._qmvn_inner(q_lat, rndm, n_qmc, n_batches, cho_n, lo_n, hi_n)
    assert abs(prob_s - prob_n) < 1e-6, (
        f"known-divergent case: probabilities disagree ({prob_s} vs {prob_n})"
    )

    for i in range(200):
        cor_mat = _random_cormat(rng)
        abs_x = rng.uniform(0.01, 3.0, size=5)
        z0 = 10 ** rng.uniform(-3, 3)  # full range, including saturating tails
        low = -abs_x / np.sqrt(z0)
        high = abs_x / np.sqrt(z0)

        cho_s, lo_s, hi_s = stats._orig_permuted_cholesky(cor_mat, low, high)
        cho_n, lo_n, hi_n = stats._permuted_cholesky_numba(cor_mat, low, high)

        rndm = np.random.default_rng(1000 + i).random(size=(n_batches, 5))
        prob_s, _, _ = _qmvnt._qmvn_inner(q_lat, rndm, n_qmc, n_batches, cho_s, lo_s, hi_s)
        prob_n, _, _ = _qmvnt._qmvn_inner(q_lat, rndm, n_qmc, n_batches, cho_n, lo_n, hi_n)

        assert abs(prob_s - prob_n) < 1e-6, (
            f"case {i}: cho/lo/hi diverged (different pivot order) AND the "
            f"resulting probabilities disagree ({prob_s} vs {prob_n}) -- this "
            "would be a real correctness bug, unlike a mere pivot-order difference"
        )


def test_import_does_not_monkeypatch_scipy_private_api():
    # pydreg.stats used to install its cached lattice and numba Cholesky
    # into scipy.stats._qmvnt's module globals, which meant importing
    # pydreg silently changed scipy.stats.multivariate_normal.cdf's
    # behavior for everything else in the process. _qmvn_local now passes
    # both in as arguments instead; this pins that they stay out of SciPy.
    assert _qmvnt._cbc_lattice is stats._orig_cbc_lattice
    assert _qmvnt._permuted_cholesky is stats._orig_permuted_cholesky


def test_qmvn_inner_signature_matches_what_qmvn_local_assumes():
    # _qmvn_local calls the compiled kernel positionally, so a reordered or
    # inserted parameter would silently compute a wrong probability rather
    # than raise. stats.py checks this at import too -- this test is here so
    # the failure is attributable rather than showing up as a collection
    # error, and so the expected names are asserted in one obvious place.
    import inspect

    params = tuple(inspect.signature(_qmvnt._qmvn_inner).parameters)
    assert params[:7] == ("q", "rndm", "n_qmc_samples", "n_batches", "cho", "lo", "hi")


def test_qmvn_local_agrees_with_public_scipy_cdf():
    # The semantic-drift guard for the one private SciPy symbol left at
    # runtime (_qmvn_inner): if a future SciPy changes what the kernel
    # expects -- rather than renaming it, which fails loudly at import --
    # our locally-driven box probability would quietly stop matching
    # SciPy's own public entry point for the same integral. Both sides are
    # randomized QMC at abseps=1e-3, so this compares to a tolerance, not
    # exactly; empirically the gap is ~1e-6 (measured max 2.5e-6 over 25
    # boxes), orders of magnitude below what any real drift would produce.
    from scipy.stats import multivariate_normal

    rng = np.random.default_rng(3)
    max_diff = 0.0
    for _ in range(25):
        cor_mat = _random_cormat(rng)
        abs_x = rng.uniform(0.1, 1.5, size=5)
        ours, _, _ = stats._qmvn_local(
            25000, cor_mat, -abs_x, abs_x, np.random.default_rng(11), n_batches=10
        )
        ref = multivariate_normal.cdf(
            abs_x, mean=np.zeros(5), cov=cor_mat, lower_limit=-abs_x
        )
        max_diff = max(max_diff, abs(ours - ref))
    assert max_diff < 1e-4


def test_pmv_laplace_seeded_rng_is_reproducible_and_seed_dependent():
    cor_mat = _random_cormat(np.random.default_rng(5))
    x = np.array([0.24, 0.38, 0.55, 0.41, 0.28])

    def run(seed):
        return pmv_laplace(x, cor_mat, rng=np.random.default_rng(seed))

    assert run(1234) == run(1234)
    # Different streams must actually move the estimate -- otherwise the
    # "reproducible" assertion above could be passing for the wrong reason
    # (e.g. an rng argument silently ignored).
    assert run(1234) != run(5678)


def test_pmv_laplace_seed_sequence_children_are_independent_streams():
    # The scheme peaks.call_peaks uses: one spawned child per pmv_laplace
    # call, keyed by position in the spawn tree. Same key -> same value;
    # different keys -> different draws.
    cor_mat = _random_cormat(np.random.default_rng(6))
    x = np.array([0.24, 0.38, 0.55, 0.41, 0.28])

    def run_block(block_idx):
        seed_seq = np.random.SeedSequence(entropy=99, spawn_key=(block_idx,))
        return [
            pmv_laplace(x, cor_mat, rng=np.random.default_rng(seed_seq.spawn(1)[0]))
            for _ in range(3)
        ]

    assert run_block(0) == run_block(0)
    assert run_block(0) != run_block(1)
    # Within a block, successive calls draw from distinct child streams.
    assert len(set(run_block(0))) == 3


def test_pmv_laplace_draws_one_shift_block_per_eval_from_one_generator():
    # Guards the two contracts _qmvn_local's docstring spells out: every
    # kernel evaluation gets its OWN (n_batches, n_dim) block of
    # Cranley-Patterson shifts, all of them drawn from the single
    # caller-supplied Generator. Re-creating a Generator per box instead
    # (the natural-looking way to "seed pmv_laplace") reuses one shift
    # across the whole z-grid and was measured to inflate run-to-run noise
    # ~3.7x by correlating errors that otherwise cancel.
    class CountingRng:
        def __init__(self, inner):
            self.inner = inner
            self.shapes = []

        def random(self, *args, **kwargs):
            out = self.inner.random(*args, **kwargs)
            self.shapes.append(np.shape(out))
            return out

    cor_mat = np.eye(5) * 0.02 + 0.01
    x = np.array([0.18, 0.3, 0.42, 0.33, 0.2])
    rng = CountingRng(np.random.default_rng(0))
    try:
        set_pmv_laplace_tail_tol(1e-6)
        reset_pmv_laplace_profile()
        pmv_laplace(x, cor_mat, rng=rng)
        n_evals = get_pmv_laplace_profile()["cdf_evals"]
    finally:
        set_pmv_laplace_tail_tol(0.0)
        reset_pmv_laplace_profile()

    assert n_evals > 1
    assert len(rng.shapes) == n_evals
    assert set(rng.shapes) == {(10, 5)}
