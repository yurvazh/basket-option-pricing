"""Annual covariance estimation from historical daily log returns."""

import numpy as np


def estimate_covariance(log_returns, steps_per_year, shrinkage=0.0):
    centered = log_returns - log_returns.mean(axis=0)
    sample = (centered.T @ centered) * (steps_per_year / (len(centered) - 1))
    diagonal = np.diag(np.diag(sample))
    return (1 - shrinkage) * sample + shrinkage * diagonal
