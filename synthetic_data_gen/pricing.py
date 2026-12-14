"""Annual covariance estimation and European basket call pricing."""

import numpy as np


def estimate_covariance(log_returns, steps_per_year, shrinkage=0.0):
    centered = log_returns - log_returns.mean(axis=0)
    sample = (centered.T @ centered) * (steps_per_year / (len(centered) - 1))
    diagonal = np.diag(np.diag(sample))
    return (1 - shrinkage) * sample + shrinkage * diagonal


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


def discounted_payoffs(spots, weights, strike, rate, horizon, covariance, normals):
    terminal = terminal_spots(spots, rate, horizon, covariance, normals)
    basket = terminal @ weights
    return np.exp(-rate * horizon) * np.maximum(basket - strike, 0)


def mc_summary(samples):
    return float(samples.mean()), float(samples.std(ddof=1) / np.sqrt(len(samples)))
