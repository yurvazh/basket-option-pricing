"""Independent numerical references and comparable MC prefixes."""

from time import perf_counter

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

from .pricing import discounted_payoffs, mc_summary


PATH_COUNTS = (128, 512, 2048, 8192, 32768)
RQMC_POWER = 13
RQMC_REPEATS = 8


def reference_prices(cases, *, seed, power=RQMC_POWER, repeats=RQMC_REPEATS):
    if power < 1 or repeats < 2:
        raise ValueError("Require power >= 1 and at least two scrambles.")
    output = np.empty((len(cases.ids), 2))
    for index, case_id in enumerate(cases.ids):
        rng = np.random.default_rng(np.random.SeedSequence([seed, int(case_id)]))
        inputs = cases.pricing_inputs(index)
        replicate_means = []
        for _ in range(repeats):
            sampler = qmc.Sobol(d=cases.spots.shape[1], scramble=True, bits=52, rng=rng)
            uniform = sampler.random_base2(power)
            eps = np.finfo(uniform.dtype).eps
            normals = ndtri(np.clip(uniform, eps, 1 - eps))
            replicate_means.append(discounted_payoffs(*inputs, normals).mean())
        output[index] = mc_summary(np.asarray(replicate_means))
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
