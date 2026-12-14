from dataclasses import replace
import json
from math import erf, exp, log, sqrt
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from .generate import Config, generate_case, write_dataset
from thesis.correlation_estimation.code.estimators import estimate_covariance
from thesis.monte_carlo.code.pricing import basket_call_payoff, covariance_root, discounted_payoffs, mc_summary


class PricingTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(182)

    def test_psd_rank_deficient_and_shrunk(self):
        returns = self.rng.normal(size=(6, 14)) * 0.02
        sample = np.cov(returns, rowvar=False, ddof=1) * 252
        for shrinkage in (0.0, 0.15, 1.0):
            cov = estimate_covariance(returns, 252, shrinkage)
            expected = (1 - shrinkage) * sample + shrinkage * np.diag(np.diag(sample))
            np.testing.assert_allclose(cov, expected, atol=1e-14)
            self.assertGreaterEqual(np.linalg.eigvalsh(cov).min(), -1e-12)
            root = covariance_root(cov)
            np.testing.assert_allclose(root @ root, cov, atol=1e-12)
        with self.assertRaises(ValueError):
            covariance_root(np.array([[1.0, 2.0], [2.0, 1.0]]))

    def test_call_payoff_uses_the_weighted_basket_at_expiry(self):
        terminal = np.array([[90.0, 100.0], [105.0, 80.0], [110.0, 90.0]])
        weights = np.array([0.6, 0.4])
        expected = np.array([0.0, 0.0, 7.0])
        np.testing.assert_allclose(basket_call_payoff(terminal, weights, 95.0), expected)

    def test_zero_volatility_and_at_expiry(self):
        spots = np.array([80.0, 120.0])
        weights = np.array([0.25, 0.75])
        normals = self.rng.normal(size=(32, 2))
        rate, horizon = 0.04, 0.7
        for strike in (0.0, 100.0, 150.0):
            payoffs = discounted_payoffs(spots, weights, strike, rate, horizon, np.zeros((2, 2)), normals)
            expected = max(spots @ weights - strike * exp(-rate * horizon), 0)
            np.testing.assert_allclose(payoffs, expected, atol=1e-13)
            self.assertLess(mc_summary(payoffs)[1], 1e-13)
        at_expiry = discounted_payoffs(spots, weights, 105, rate, 0, np.eye(2), normals)
        np.testing.assert_allclose(at_expiry, 5)

    def test_mc_respects_no_arbitrage_bounds_with_sampling_tolerance(self):
        spots = np.array([80.0, 120.0])
        weights = np.array([0.25, 0.75])
        covariance = np.array([[0.04, -0.02], [-0.02, 0.16]])
        rate, horizon = 0.03, 1.5
        normals = self.rng.normal(size=(65536, 2))
        for strike in (0.0, 10.0, 110.0, 180.0):
            payoffs = discounted_payoffs(spots, weights, strike, rate, horizon, covariance, normals)
            price, se = mc_summary(payoffs)
            basket = spots @ weights
            lower = max(basket - strike * exp(-rate * horizon), 0)
            self.assertTrue(np.all(payoffs >= 0))
            self.assertGreaterEqual(price + 5 * se, lower)
            self.assertLessEqual(price - 5 * se, basket)

    def test_one_asset_black_scholes(self):
        spot, strike, rate, horizon, vol = 100.0, 105.0, 0.03, 0.8, 0.25
        d1 = (log(spot / strike) + (rate + vol**2 / 2) * horizon) / (vol * sqrt(horizon))
        d2 = d1 - vol * sqrt(horizon)

        def cdf(x):
            return (1 + erf(x / sqrt(2))) / 2

        analytic = spot * cdf(d1) - strike * exp(-rate * horizon) * cdf(d2)
        normals = self.rng.normal(size=(131072, 1))
        payoffs = discounted_payoffs(
            np.array([spot]), np.ones(1), strike, rate, horizon, np.array([[vol**2]]), normals
        )
        price, se = mc_summary(payoffs)
        self.assertLess(abs(price - analytic), 4 * se)

    def test_permutation_and_homogeneity(self):
        spots = np.array([84.0, 109.0, 123.0])
        weights = np.array([0.13, 0.27, 0.6])
        returns = self.rng.normal(size=(20, 3)) * 0.02
        covariance = estimate_covariance(returns, 252, 0.05)
        normals = self.rng.normal(size=(4096, 3))
        baseline = discounted_payoffs(spots, weights, 108, 0.04, 0.7, covariance, normals)
        permutation = [2, 0, 1]
        permuted_cov = estimate_covariance(returns[:, permutation], 252, 0.05)
        np.testing.assert_allclose(permuted_cov, covariance[np.ix_(permutation, permutation)])
        permuted = discounted_payoffs(
            spots[permutation], weights[permutation], 108, 0.04, 0.7,
            permuted_cov, normals[:, permutation],
        )
        scaled = discounted_payoffs(spots * 3, weights, 324, 0.04, 0.7, covariance, normals)
        np.testing.assert_allclose(baseline, permuted, atol=1e-12)
        np.testing.assert_allclose(3 * baseline, scaled, atol=1e-12)

    def test_splitting_an_asset_preserves_payoffs(self):
        spots = np.array([80.0, 120.0])
        weights = np.array([0.25, 0.75])
        covariance = np.array([[0.04, 0.0], [0.0, 0.16]])
        split_normals = self.rng.normal(size=(4096, 3))
        # Match the direction of the duplicated asset under the symmetric root.
        normals = np.column_stack((split_normals[:, 0], split_normals[:, 1:].sum(axis=1) / sqrt(2)))
        indices = [0, 1, 1]
        baseline = discounted_payoffs(spots, weights, 105, 0.04, 0.7, covariance, normals)
        split = discounted_payoffs(
            spots[indices], np.array([0.25, 0.45, 0.30]), 105, 0.04, 0.7,
            covariance[np.ix_(indices, indices)], split_normals,
        )
        np.testing.assert_allclose(baseline, split, atol=1e-10)


class DatasetTests(unittest.TestCase):
    config = Config(419, 3, [1, 4, 8], 6, 252, 0.05, 2048)

    def test_reproducibility_schema_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            first = Path(temp) / "first"
            second = Path(temp) / "second"
            write_dataset(self.config, first)
            write_dataset(self.config, second)
            with self.assertRaises(FileExistsError):
                write_dataset(self.config, first)
            self.assertEqual(len(list(first.iterdir())), 6)
            for file in first.iterdir():
                self.assertEqual(file.read_bytes(), (second / file.name).read_bytes())
                if file.suffix == ".jsonl":
                    rows = [json.loads(line) for line in file.read_text().splitlines()]
                    self.assertEqual([row["case_id"] for row in rows], [0, 1, 2])
            rows = [json.loads(line) for line in (first / "features.jsonl").read_text().splitlines()]
            self.assertEqual([row["dimension"] for row in rows], [1, 4, 8])
            self.assertNotEqual(generate_case(self.config, 0), generate_case(replace(self.config, seed=420), 0))

    def test_features_and_plugin_reconstructed_from_past(self):
        case_id = 2
        case = generate_case(self.config, case_id)
        history = case["history"]
        features = case["features"]
        self.assertEqual(set(features), {
            "dimension", "spot_t", "annual_covariance", "annual_volatility",
            "weights", "strike", "rate", "h_years", "basket_spot_t",
        })
        self.assertEqual(history["offsets_in_steps"], list(range(-self.config.history_steps, 1)))
        prices = np.array(history["spots"])
        np.testing.assert_array_equal(prices[-1], features["spot_t"])
        returns = np.diff(np.log(prices), axis=0)
        np.testing.assert_array_equal(returns, history["log_returns"])
        estimated = estimate_covariance(returns, self.config.steps_per_year, self.config.shrinkage)
        np.testing.assert_allclose(estimated, features["annual_covariance"])
        np.testing.assert_allclose(np.sqrt(np.diag(estimated)), features["annual_volatility"])
        rng = np.random.default_rng(np.random.SeedSequence([self.config.seed, case_id, 4]))
        normals = rng.standard_normal((self.config.mc_paths, features["dimension"]))
        samples = discounted_payoffs(
            prices[-1], np.array(features["weights"]), features["strike"], features["rate"],
            features["h_years"], estimated, normals,
        )
        price, se = mc_summary(samples)
        self.assertEqual(case["labels"], {
            "price": price, "mc_standard_error": se,
            "positive_payoff_count": int(np.count_nonzero(samples)),
        })

    def test_changing_future_does_not_change_features_or_labels(self):
        baseline = generate_case(self.config, 1)
        with patch("thesis.dataset_generation.code.generate.terminal_spots", return_value=np.full(4, 999.0)):
            altered_future = generate_case(self.config, 1)
        self.assertEqual(baseline["features"], altered_future["features"])
        self.assertEqual(baseline["labels"], altered_future["labels"])
        self.assertEqual(baseline["oracle"], altered_future["oracle"])
        self.assertNotEqual(baseline["future"], altered_future["future"])

    def test_oracle_uses_simulator_covariance_and_shared_normals(self):
        with patch("thesis.dataset_generation.code.generate.discounted_payoffs", wraps=discounted_payoffs) as spy:
            result = generate_case(self.config, 1)
        plugin_args, oracle_args = (call.args for call in spy.call_args_list)
        np.testing.assert_array_equal(plugin_args[-2], result["features"]["annual_covariance"])
        self.assertFalse(np.allclose(oracle_args[-2], plugin_args[-2]))
        np.testing.assert_array_equal(oracle_args[-1], plugin_args[-1])

        # Independently replay the simulator's draw of volatility and common correlation.
        regime = np.random.default_rng(np.random.SeedSequence([self.config.seed, 1, 0]))
        regime.uniform(50, 150, 4)
        regime.uniform(-0.05, 0.15, 4)
        vol = regime.uniform(0.10, 0.60, 4)
        rho = regime.uniform(0, 0.90)
        expected = np.outer(vol, vol) * rho
        np.fill_diagonal(expected, vol**2)
        np.testing.assert_allclose(oracle_args[-2], expected)
        oracle_payoffs = discounted_payoffs(*oracle_args)
        differences = discounted_payoffs(*plugin_args) - oracle_payoffs
        self.assertEqual(result["oracle"]["positive_payoff_count"], np.count_nonzero(oracle_payoffs))
        self.assertAlmostEqual(result["oracle"]["plug_in_minus_oracle"], differences.mean())
        self.assertAlmostEqual(
            result["oracle"]["paired_mc_standard_error"],
            differences.std(ddof=1) / sqrt(len(differences)),
        )

    def test_repricing_changes_only_mc_outputs(self):
        first = generate_case(self.config, 1)
        repricing_config = replace(self.config, pricing_seed=0, mc_paths=4096)
        second = generate_case(repricing_config, 1)
        for key in ("features", "history", "future"):
            self.assertEqual(first[key], second[key])
        self.assertNotEqual(first["labels"], second["labels"])
        self.assertNotEqual(first["oracle"], second["oracle"])
        self.assertLessEqual(second["labels"]["positive_payoff_count"], repricing_config.mc_paths)
        with self.assertRaises(ValueError):
            replace(self.config, pricing_seed=-1)

    def test_failed_write_can_be_retried(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "dataset"
            first = generate_case(self.config, 0)
            with patch("thesis.dataset_generation.code.generate.generate_case", side_effect=[first, ValueError("invalid case")]):
                with self.assertRaisesRegex(ValueError, "invalid case"):
                    write_dataset(self.config, output)
            self.assertFalse(output.exists())
            write_dataset(self.config, output)
            manifest = json.loads((output / "manifest.json").read_text())
            self.assertEqual(manifest["config"]["cases"], self.config.cases)


if __name__ == "__main__":
    unittest.main()
