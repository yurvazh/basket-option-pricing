"""Moment matching prices and analytical moments of a discounted basket."""

import numpy as np
from scipy.special import ndtr


def moment_matching(cases):
    basket = cases.basket
    exposure = cases.spots * cases.weights / basket[:, None]
    covariance = np.expm1(cases.horizon[:, None, None] * cases.covariance)
    relative_variance = np.einsum("ni,nij,nj->n", exposure, covariance, exposure)
    log_sd = np.sqrt(np.log1p(np.maximum(relative_variance, 0)))
    discounted_strike = cases.strike * np.exp(-cases.rate * cases.horizon)
    price = np.maximum(basket - discounted_strike, 0)
    stochastic = (log_sd > 0) & (discounted_strike > 0)
    sd = log_sd[stochastic]
    d1 = np.log(basket[stochastic] / discounted_strike[stochastic]) / sd + sd / 2
    price[stochastic] = basket[stochastic] * ndtr(d1) - discounted_strike[stochastic] * ndtr(d1 - sd)
    return price


def basket_shape(exposure, terminal_covariance):
    """Variance, skewness and excess kurtosis of the mean-one discounted basket."""
    pair = np.expm1(terminal_covariance)
    pair_exposure = np.einsum("nij,nj->ni", pair, exposure)
    variance = np.maximum(np.sum(exposure * pair_exposure, axis=1), 0)
    third_centered = 3 * np.sum(exposure * pair_exposure**2, axis=1) + np.einsum(
        "ni,nj,nk,nij,nik,njk->n", exposure, exposure, exposure, pair, pair, pair, optimize=True,
    )
    growth = pair + 1
    fourth = np.einsum(
        "ni,nj,nk,nl,nij,nik,nil,njk,njl,nkl->n", exposure, exposure, exposure, exposure,
        growth, growth, growth, growth, growth, growth, optimize="greedy",
    )
    fourth_centered = fourth - 1 - 6 * variance - 4 * third_centered
    nondegenerate = variance > 1e-12
    skew = np.divide(third_centered, variance**1.5, out=np.zeros_like(variance), where=nondegenerate)
    kurtosis = np.divide(fourth_centered, variance**2, out=np.full_like(variance, 3), where=nondegenerate)
    return variance, skew, kurtosis - 3


def shifted_lognormal_price(discounted_strike, variance, skew, fallback):
    """Three-moment shifted-lognormal call, normalized to a mean-one basket."""
    price = fallback.copy()
    mask = (variance > 1e-12) & (skew > 0)
    # Solves u**3 + 3*u = skew for u = lognormal coefficient of variation.
    u = 2 * np.sinh(np.arcsinh(skew[mask] / 2) / 3)
    scale = np.sqrt(variance[mask]) / u
    log_sd = np.sqrt(np.log1p(u**2))
    strike_above_shift = discounted_strike[mask] - (1 - scale)
    value = 1 - discounted_strike[mask]
    stochastic = strike_above_shift > 0
    diff = strike_above_shift[stochastic]
    d1 = np.log(scale[stochastic] / diff) / log_sd[stochastic] + log_sd[stochastic] / 2
    value[stochastic] = scale[stochastic] * ndtr(d1) - diff * ndtr(d1 - log_sd[stochastic])
    price[mask] = value
    return np.clip(price, np.maximum(1 - discounted_strike, 0), 1)
