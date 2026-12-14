import unittest

import numpy as np

from .estimators import estimate_covariance

from .run import DIMENSION, REGIMES, STEPS_PER_YEAR, UPPER, correlation_estimates, price_differences, simulate_case


class CorrelationHistoryTests(unittest.TestCase):
    def test_estimates_agree_with_current_covariance_estimator(self):
        case = simulate_case("equicorrelation", np.random.default_rng(392))
        window = case.log_returns[-64:]
        pearson, shrunk, pooled = correlation_estimates(window)
        np.testing.assert_allclose(pearson, np.corrcoef(window, rowvar=False), atol=1e-14)
        covariance = estimate_covariance(window, STEPS_PER_YEAR, shrinkage=0.05)
        vol = np.sqrt(covariance.diagonal())
        np.testing.assert_allclose(shrunk, covariance / np.outer(vol, vol), atol=1e-14)
        np.testing.assert_allclose(pooled[UPPER], pearson[UPPER].mean())

    def test_estimates_and_truth_are_psd(self):
        for regime in REGIMES:
            case = simulate_case(regime, np.random.default_rng(541))
            self.assertGreaterEqual(np.linalg.eigvalsh(case.true_corr).min(), 0)
            # Fewer returns than assets makes the Pearson matrix singular.
            estimates = correlation_estimates(case.log_returns[-4:])
            np.testing.assert_array_equal(estimates.diagonal(axis1=1, axis2=2), np.ones((3, DIMENSION)))
            self.assertGreaterEqual(np.linalg.eigvalsh(estimates).min(), -1e-12)

    def test_matching_true_correlation_gives_exact_zero_price_delta(self):
        case = simulate_case("two_blocks", np.random.default_rng(807))
        delta, se = price_differences(case, case.true_corr[None, None], np.random.default_rng(902))
        np.testing.assert_array_equal(delta, 0)
        np.testing.assert_array_equal(se, 0)


if __name__ == "__main__":
    unittest.main()
