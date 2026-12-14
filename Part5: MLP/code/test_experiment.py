from dataclasses import replace
from math import erfc, exp, log, sqrt
import unittest

import numpy as np

from .data import Cases
from thesis.moment_matching.code.formulas import moment_matching
from thesis.monte_carlo.code.numerics import PATH_COUNTS, mc_prefixes, reference_prices


def one_asset():
    return Cases(
        ids=np.array([11]), spots=np.array([[100.0]]), weights=np.array([[1.0]]),
        covariance=np.array([[[0.04]]]), strike=np.array([103.0]), rate=np.array([0.03]),
        horizon=np.array([0.8]), price=np.array([0.0]), standard_error=np.array([0.0]),
        positive_count=np.array([0]), seed=2000, paths=8192,
    )


def black_scholes():
    log_sd = 0.2 * sqrt(0.8)
    d1 = (log(100 / 103) + 0.03 * 0.8) / log_sd + 0.5 * log_sd
    return 50 * erfc(-d1 / sqrt(2)) - 103 * exp(-0.03 * 0.8) * erfc(-(d1 - log_sd) / sqrt(2)) / 2


class ExperimentTests(unittest.TestCase):
    def test_moment_matching_equals_black_scholes_for_one_asset(self):
        cases = one_asset()
        self.assertAlmostEqual(moment_matching(cases)[0], black_scholes(), places=12)
        deterministic = replace(cases, covariance=np.zeros_like(cases.covariance), strike=np.array([95.0]))
        self.assertAlmostEqual(moment_matching(deterministic)[0], 100 - 95 * exp(-0.03 * 0.8))

    def test_model_inputs_exclude_labels_and_are_homogeneous(self):
        cases = one_asset()
        scaled = replace(cases, spots=2 * cases.spots, strike=2 * cases.strike, price=np.array([999.0]))
        np.testing.assert_array_equal(cases.model_inputs(), scaled.model_inputs())
        self.assertAlmostEqual(moment_matching(scaled)[0], 2 * moment_matching(cases)[0])

    def test_controlled_mc_matches_black_scholes_for_one_asset(self):
        cases = one_asset()
        price, standard_error = reference_prices(cases, seed=17, paths=4096, pilot_paths=512)
        self.assertAlmostEqual(price[0], black_scholes(), places=10)
        self.assertLess(standard_error[0], 1e-10)

    def test_mc_prefixes_are_reproducible(self):
        first, se, _ = mc_prefixes(one_asset(), seed=3432)
        second, se2, _ = mc_prefixes(one_asset(), seed=3432)
        self.assertEqual(first.shape, (1, len(PATH_COUNTS)))
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(se, se2)
        self.assertLess(se[0, -1], se[0, 0])
        self.assertLess(abs(first[0, -1] - black_scholes()), 5 * se[0, -1])


if __name__ == "__main__":
    unittest.main()
