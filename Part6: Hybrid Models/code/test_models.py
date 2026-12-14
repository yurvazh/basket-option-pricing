from dataclasses import replace
import unittest

import numpy as np

from thesis.mlp.code.data import Cases

from thesis.moment_matching.code.formulas import basket_shape

from .models import prepare, with_price_features


def sample_case():
    return Cases(
        ids=np.array([11]), spots=np.array([[100.0, 120.0, 90.0]]),
        weights=np.array([[0.35, 0.25, 0.40]]),
        covariance=np.array([[[0.04, 0.013, 0.008], [0.013, 0.1225, 0.032], [0.008, 0.032, 0.09]]]),
        strike=np.array([104.0]), rate=np.array([0.025]), horizon=np.array([1.4]),
        price=np.array([0.0]), standard_error=np.array([0.0]), positive_count=np.array([0]),
        seed=9726, paths=8192,
    )


class HybridTests(unittest.TestCase):
    def test_single_lognormal_moments(self):
        log_variance = 0.14
        variance, skew, kurtosis = basket_shape(np.ones((1, 1)), np.array([[[log_variance]]]))
        growth = np.exp(log_variance)
        np.testing.assert_allclose(variance, growth - 1)
        np.testing.assert_allclose(skew, (growth + 2) * np.sqrt(growth - 1))
        np.testing.assert_allclose(kurtosis, growth**4 + 2 * growth**3 + 3 * growth**2 - 6)

    def test_single_asset_two_and_three_moment_prices_agree(self):
        case = sample_case()
        single = replace(case, spots=case.spots[:, :1], weights=np.ones((1, 1)), covariance=case.covariance[:, :1, :1])
        prepared = prepare(single)
        self.assertGreater(prepared.mm2[0], prepared.lower[0])
        np.testing.assert_allclose(prepared.mm2, prepared.mm3, atol=1e-12)

    def test_normalized_features_invariant_under_rescale_and_permutation(self):
        case = sample_case()
        permutation = [2, 0, 1]
        transformed = replace(
            case, spots=3 * case.spots[:, permutation], weights=case.weights[:, permutation],
            covariance=case.covariance[:, permutation][:, :, permutation], strike=3 * case.strike,
            price=np.array([12345.0]),
        )
        reference, candidate = prepare(case), prepare(transformed)
        np.testing.assert_allclose(candidate.features, reference.features, atol=1e-10)
        np.testing.assert_allclose(candidate.mm2, reference.mm2, atol=1e-12)
        np.testing.assert_allclose(candidate.mm3, reference.mm3, atol=1e-12)

    def test_analytic_price_features_are_appended_without_changing_the_anchor(self):
        data = prepare(sample_case())
        augmented = with_price_features(data, ("mm2", "mm3"))
        np.testing.assert_array_equal(augmented.features[:, :7], data.features)
        np.testing.assert_allclose(augmented.features[:, 7], data.mm2, rtol=1e-6)
        np.testing.assert_allclose(augmented.features[:, 8], data.mm3, rtol=1e-6)
        np.testing.assert_array_equal(augmented.anchor("direct"), np.zeros(1))

    def test_zero_volatility_collapses_bounds_to_intrinsic_value(self):
        case = sample_case()
        case = replace(case, covariance=np.zeros_like(case.covariance))
        prepared = prepare(case)
        np.testing.assert_array_equal(prepared.upper, prepared.lower)
        np.testing.assert_allclose(prepared.mm2, prepared.lower, atol=1e-12)
        np.testing.assert_allclose(prepared.mm3, prepared.lower, atol=1e-12)
        self.assertTrue(np.isfinite(prepared.features).all())


if __name__ == "__main__":
    unittest.main()
