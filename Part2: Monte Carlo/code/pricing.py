"""Risk-neutral terminal simulation and European basket call pricing."""

import numpy as np


def covariance_root(covariance):
    """Symmetric PSD square root, including singular covariance matrices."""
    values, vectors = np.linalg.eigh(covariance)
    tolerance = 1e-12 * np.max(np.abs(values))
    if np.any(values < -tolerance):
        raise ValueError("Covariance must be positive semidefinite")
    return (vectors * np.sqrt(np.maximum(values, 0))) @ vectors.T


def terminal_spots(spots, drift, horizon, covariance, normals):
    shocks = normals @ covariance_root(covariance)
    log_growth = (drift - 0.5 * np.diag(covariance)) * horizon
    return spots * np.exp(log_growth + np.sqrt(horizon) * shocks)


def basket_call_payoff(terminal_spots, weights, strike):
    """Undiscounted cash payoff at expiry for each vector of terminal prices."""
    basket = terminal_spots @ weights
    return np.maximum(basket - strike, 0)


def discounted_payoffs(spots, weights, strike, rate, horizon, covariance, normals):
    terminal = terminal_spots(spots, rate, horizon, covariance, normals)
    return np.exp(-rate * horizon) * basket_call_payoff(terminal, weights, strike)


def mc_summary(samples):
    return float(samples.mean()), float(samples.std(ddof=1) / np.sqrt(len(samples)))
