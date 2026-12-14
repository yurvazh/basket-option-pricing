"""Measure historical correlation recovery and its effect on basket call pricing."""

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc
from threadpoolctl import threadpool_limits

from thesis.monte_carlo.code.pricing import covariance_root, discounted_payoffs

from .estimators import estimate_covariance

DIMENSION = 6
STEPS_PER_YEAR = 252
WINDOWS = (21, 64, 126, 252)
REGIMES = ("equicorrelation", "two_blocks")
METHODS = ("pearson", "shrink_05", "pooled")
UPPER = np.triu_indices(DIMENSION, 1)
RQMC_POWER = 12
RQMC_REPEATS = 4


@dataclass(frozen=True)
class Case:
    log_returns: np.ndarray
    true_corr: np.ndarray
    volatility: np.ndarray
    spots: np.ndarray
    weights: np.ndarray
    strike: float
    rate: float
    horizon: float

    @property
    def basket(self):
        return self.spots @ self.weights


def equicorrelation(rho):
    return np.eye(DIMENSION) * (1 - rho) + rho


def simulate_case(regime, rng):
    if regime == "equicorrelation":
        corr = equicorrelation(rng.uniform(0, 0.90))
    else:
        # The shared factor and the group factors together form a PSD matrix.
        base = rng.uniform(0.05, 0.45)
        group_labels = rng.permutation(np.repeat(np.arange(2), DIMENSION // 2))
        exposure = np.eye(2)[group_labels] * np.sqrt(rng.uniform(0.20, 0.90 - base, 2))
        corr = base + exposure @ exposure.T
        np.fill_diagonal(corr, 1.0)

    vol = rng.uniform(0.10, 0.60, DIMENSION)
    initial = rng.uniform(50, 150, DIMENSION)
    drift = rng.uniform(-0.05, 0.15, DIMENSION)
    true_cov = corr * np.outer(vol, vol)
    dt = 1 / STEPS_PER_YEAR
    normals = rng.standard_normal((max(WINDOWS), DIMENSION))
    returns = (drift - vol**2 / 2) * dt + np.sqrt(dt) * (normals @ covariance_root(true_cov))
    spots = initial * np.exp(returns.sum(axis=0))
    weights = rng.dirichlet(np.ones(DIMENSION))
    strike = rng.uniform(0.70, 1.30) * (spots @ weights)
    return Case(returns, corr, vol, spots, weights, strike, rng.uniform(0, 0.10), rng.uniform(0.1, 2))


def correlation_estimates(log_returns):
    empirical = estimate_covariance(log_returns, STEPS_PER_YEAR)
    sd = np.sqrt(empirical.diagonal())
    pearson = empirical / np.outer(sd, sd)
    np.fill_diagonal(pearson, 1.0)
    return np.stack((
        pearson,
        0.95 * pearson + 0.05 * np.eye(DIMENSION),
        equicorrelation(pearson[UPPER].mean()),
    ))


def price_differences(case, estimates, rng):
    """Price with true volatility on both sides to isolate correlation error."""
    arguments = (case.spots, case.weights, case.strike, case.rate, case.horizon)
    vol_scale = np.outer(case.volatility, case.volatility)
    matrices = estimates.reshape(-1, DIMENSION, DIMENSION) * vol_scale
    differences = []
    for _ in range(RQMC_REPEATS):
        sampler = qmc.Sobol(d=DIMENSION, bits=52, scramble=True, rng=rng)
        uniform = sampler.random_base2(RQMC_POWER)
        eps = np.finfo(uniform.dtype).eps
        normals = ndtri(np.clip(uniform, eps, 1 - eps))
        oracle = discounted_payoffs(*arguments, case.true_corr * vol_scale, normals)
        replicate = [
            np.mean(discounted_payoffs(*arguments, matrix, normals) - oracle)
            for matrix in matrices
        ]
        differences.append(replicate)
    differences = np.asarray(differences) * (10000 / case.basket)
    output_shape = estimates.shape[:-2]
    return (
        differences.mean(axis=0).reshape(output_shape),
        (differences.std(axis=0, ddof=1) / np.sqrt(RQMC_REPEATS)).reshape(output_shape),
    )


def analyze_regime(regime, regime_index, cases, priced_cases, seed):
    errors = np.empty((cases, len(WINDOWS), len(METHODS), len(UPPER[0])))
    price_delta = np.empty((priced_cases, len(WINDOWS), len(METHODS)))
    price_se = np.empty_like(price_delta)
    for case_id in range(cases):
        case_rng = np.random.default_rng(np.random.SeedSequence([seed, regime_index, case_id, 0]))
        case = simulate_case(regime, case_rng)
        estimates = np.stack([
            correlation_estimates(case.log_returns[-window:]) for window in WINDOWS
        ])
        errors[case_id] = estimates[..., UPPER[0], UPPER[1]] - case.true_corr[UPPER]
        if case_id < priced_cases:
            rqmc_rng = np.random.default_rng(np.random.SeedSequence([seed, regime_index, case_id, 1]))
            price_delta[case_id], price_se[case_id] = price_differences(case, estimates, rqmc_rng)
    return errors, price_delta, price_se


def summarize(regime, errors, price_delta, price_se):
    for w, window in enumerate(WINDOWS):
        for m, method in enumerate(METHODS):
            corr_error = errors[:, w, m, :]
            delta = price_delta[:, w, m]
            yield {
                "regime": regime, "history_steps": window, "method": method,
                "cases": len(corr_error), "priced_cases": len(delta),
                "corr_mae": np.abs(corr_error).mean(),
                "corr_rmse": np.sqrt(np.mean(corr_error**2)),
                "corr_abs_error_p90": np.quantile(np.abs(corr_error), 0.90),
                "corr_bias": corr_error.mean(),
                "pricing_mae_bps": np.abs(delta).mean(),
                "pricing_rmse_bps": np.sqrt(np.mean(delta**2)),
                "pricing_abs_error_p90_bps": np.quantile(np.abs(delta), 0.90),
                "pricing_bias_bps": delta.mean(),
                "median_paired_rqmc_se_bps": np.median(price_se[:, w, m]),
            }


def case_rows(regime, errors, price_delta, price_se):
    for case_id, case_error in enumerate(errors):
        for w, window in enumerate(WINDOWS):
            for m, method in enumerate(METHODS):
                priced = case_id < len(price_delta)
                yield {
                    "regime": regime, "case_id": case_id, "history_steps": window, "method": method,
                    "corr_mae": np.abs(case_error[w, m]).mean(),
                    "corr_rmse": np.sqrt(np.mean(case_error[w, m] ** 2)),
                    "pricing_delta_bps": price_delta[case_id, w, m] if priced else None,
                    "paired_rqmc_se_bps": price_se[case_id, w, m] if priced else None,
                }


def write_csv(path, rows):
    records = iter(rows)
    first = next(records)
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(records)


def run(args):
    from .charts import draw

    args.output.mkdir(parents=True, exist_ok=False)
    summary = []
    details = []
    for index, regime in enumerate(REGIMES):
        errors, delta, se = analyze_regime(regime, index, args.cases, args.priced_cases, args.seed)
        summary.extend(summarize(regime, errors, delta, se))
        details.extend(case_rows(regime, errors, delta, se))
        print(f"{regime}: {args.cases} histories, {args.priced_cases} repriced", flush=True)
    write_csv(args.output / "summary.csv", summary)
    write_csv(args.output / "case_metrics.csv", details)
    draw(summary, args.output, windows=WINDOWS, regimes=REGIMES, methods=METHODS)
    manifest = {
        "seed": args.seed, "cases_per_regime": args.cases, "priced_cases_per_regime": args.priced_cases,
        "windows": WINDOWS, "dimension": DIMENSION, "steps_per_year": STEPS_PER_YEAR,
        "rqmc_replicates": RQMC_REPEATS, "rqmc_paths_per_replicate": 2**RQMC_POWER,
        "numpy_version": np.__version__,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Saved results in {args.output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cases", type=int, default=2000)
    parser.add_argument("--priced-cases", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20261214)
    args = parser.parse_args()
    if not 1 <= args.priced_cases <= args.cases or args.seed < 0:
        parser.error("Require 1 <= priced-cases <= cases and seed >= 0.")
    with threadpool_limits(limits=1):
        run(args)


if __name__ == "__main__":
    main()
