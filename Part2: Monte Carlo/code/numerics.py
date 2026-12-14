"""Independent numerical references and comparable MC prefixes."""

from time import perf_counter

import numpy as np
from scipy.special import ndtr

from .pricing import covariance_root, discounted_payoffs, mc_summary


PATH_COUNTS = (128, 512, 2048, 8192, 32768)
REFERENCE_PATHS = 131072
PILOT_PATHS = 2048
REFERENCE_METHOD = "iid_mc_geometric_control"


def _controlled_price(inputs, paths, pilot_paths, rng):
    """Use iid normals and analytical means of two correlated controls."""
    spots, weights, strike, rate, horizon, covariance = inputs
    basket_spot = spots @ weights
    exposure = spots * weights / basket_spot
    k = strike * np.exp(-rate * horizon) / basket_spot
    covariance_h = horizon * covariance
    drift = -0.5 * np.diag(covariance_h)
    root = covariance_root(covariance_h)
    geometric_variance = exposure @ covariance_h @ exposure
    mean_geometric = np.exp(drift @ exposure + 0.5 * geometric_variance)
    expected_call = max(mean_geometric - k, 0)
    if geometric_variance > 0 and k > 0:
        sd = np.sqrt(geometric_variance)
        d1 = np.log(mean_geometric / k) / sd + sd / 2
        expected_call = mean_geometric * ndtr(d1) - k * ndtr(d1 - sd)

    def simulate(size):
        log_returns = rng.standard_normal((size, len(spots))) @ root + drift
        basket = np.exp(log_returns) @ exposure
        geometric_call = np.maximum(np.exp(log_returns @ exposure) - k, 0)
        controls = np.column_stack((basket, geometric_call))
        return np.maximum(basket - k, 0), controls

    pilot_payoffs, pilot_controls = simulate(pilot_paths)
    coefficients = np.linalg.lstsq(
        pilot_controls - pilot_controls.mean(axis=0),
        pilot_payoffs - pilot_payoffs.mean(),
        rcond=None,
    )[0]
    payoffs, controls = simulate(paths)
    corrected = payoffs - (controls - np.array([1.0, expected_call])) @ coefficients
    return mc_summary(corrected * basket_spot)


def reference_prices(cases, *, seed, paths=REFERENCE_PATHS, pilot_paths=PILOT_PATHS):
    if min(paths, pilot_paths) < 2:
        raise ValueError("Both the pilot and final Monte Carlo runs need at least two paths.")
    output = np.empty((len(cases.ids), 2))
    for index, case_id in enumerate(cases.ids):
        rng = np.random.default_rng(np.random.SeedSequence([seed, int(case_id)]))
        output[index] = _controlled_price(cases.pricing_inputs(index), paths, pilot_paths, rng)
    return output[:, 0], output[:, 1]


def mc_prefixes(cases, *, seed):
    prices = np.empty((len(cases.ids), len(PATH_COUNTS)))
    standard_errors = np.empty_like(prices)
    elapsed = 0.0
    for index, case_id in enumerate(cases.ids):
        rng = np.random.default_rng(np.random.SeedSequence([seed, int(case_id)]))
        inputs = cases.pricing_inputs(index)
        start = perf_counter()
        normals = rng.standard_normal((PATH_COUNTS[-1], cases.spots.shape[1]))
        samples = discounted_payoffs(*inputs, normals)
        for column, count in enumerate(PATH_COUNTS):
            prices[index, column], standard_errors[index, column] = mc_summary(samples[:count])
        elapsed += perf_counter() - start

    return prices, standard_errors, elapsed
