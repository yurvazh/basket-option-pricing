"""Generate synthetic histories and MC labels for arithmetic basket calls."""

import argparse
from contextlib import ExitStack
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Optional

import numpy as np

from thesis.correlation_estimation.code.estimators import estimate_covariance
from thesis.monte_carlo.code.pricing import covariance_root, discounted_payoffs, mc_summary, terminal_spots


@dataclass(frozen=True)
class Config:
    seed: int
    cases: int
    dimensions: list
    history_steps: int
    steps_per_year: int
    shrinkage: float
    mc_paths: int
    pricing_seed: Optional[int] = None

    def __post_init__(self):
        for name, minimum in {
            "seed": 0, "cases": 1, "history_steps": 2, "steps_per_year": 1, "mc_paths": 2,
        }.items():
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if not isinstance(self.dimensions, list) or not self.dimensions or any(
            type(d) is not int or d < 1 for d in self.dimensions
        ):
            raise ValueError("dimensions must be a nonempty list of positive integers")
        if type(self.shrinkage) not in (int, float) or not 0 <= self.shrinkage <= 1:
            raise ValueError("shrinkage must be in [0, 1]")
        if self.pricing_seed is not None and (
            type(self.pricing_seed) is not int or self.pricing_seed < 0
        ):
            raise ValueError("pricing_seed must be a nonnegative integer or null")


def generate_case(config, case_id):
    regime_rng, history_rng, contract_rng, future_rng = (
        np.random.default_rng(np.random.SeedSequence([config.seed, case_id, stream]))
        for stream in range(4)
    )
    pricing_seed = config.seed if config.pricing_seed is None else config.pricing_seed
    pricing_rng = np.random.default_rng(np.random.SeedSequence([pricing_seed, case_id, 4]))
    d = config.dimensions[case_id % len(config.dimensions)]
    dt = 1 / config.steps_per_year
    initial = regime_rng.uniform(50, 150, d)
    physical_drift = regime_rng.uniform(-0.05, 0.15, d)
    true_vol = regime_rng.uniform(0.10, 0.60, d)
    rho = regime_rng.uniform(0, 0.90)
    correlation = (1 - rho) * np.eye(d) + rho * np.ones((d, d))
    true_cov = correlation * np.outer(true_vol, true_vol)

    history_shocks = history_rng.standard_normal((config.history_steps, d))
    increments = (physical_drift - 0.5 * true_vol**2) * dt
    increments = increments + np.sqrt(dt) * (history_shocks @ covariance_root(true_cov))
    log_relative = np.vstack([np.zeros(d), increments.cumsum(axis=0)])
    history = initial * np.exp(log_relative)
    log_returns = np.diff(np.log(history), axis=0)
    estimated = estimate_covariance(log_returns, config.steps_per_year, config.shrinkage)

    spots = history[-1]
    weights = contract_rng.dirichlet(np.ones(d))
    basket = float(spots @ weights)
    strike = float(contract_rng.uniform(0.7, 1.3) * basket)
    rate = float(contract_rng.uniform(0, 0.10))
    horizon = float(contract_rng.uniform(0.1, 2.0))
    normals = pricing_rng.standard_normal((config.mc_paths, d))
    payoffs = discounted_payoffs(spots, weights, strike, rate, horizon, estimated, normals)
    oracle = discounted_payoffs(spots, weights, strike, rate, horizon, true_cov, normals)
    price, se = mc_summary(payoffs)
    oracle_price, oracle_se = mc_summary(oracle)
    difference, difference_se = mc_summary(payoffs - oracle)
    future = terminal_spots(spots, physical_drift, horizon, true_cov, future_rng.standard_normal(d))

    return {
        "features": {
            "dimension": d, "spot_t": spots.tolist(),
            "annual_covariance": estimated.tolist(),
            "annual_volatility": np.sqrt(np.diag(estimated)).tolist(),
            "weights": weights.tolist(), "strike": strike, "rate": rate, "h_years": horizon,
            "basket_spot_t": basket,
        },
        "history": {
            "offsets_in_steps": list(range(-config.history_steps, 1)),
            "step_years": dt, "spots": history.tolist(), "log_returns": log_returns.tolist(),
        },
        "labels": {
            "price": price, "mc_standard_error": se,
            "positive_payoff_count": int(np.count_nonzero(payoffs)),
        },
        "oracle": {
            "price": oracle_price, "mc_standard_error": oracle_se,
            "positive_payoff_count": int(np.count_nonzero(oracle)),
            "plug_in_minus_oracle": difference, "paired_mc_standard_error": difference_se,
        },
        "future": {"h_years": horizon, "spot_t_plus_h_under_p": future.tolist()},
    }


def write_dataset(config, output):
    tables = ("features", "history", "labels", "oracle", "future")
    with ExitStack() as cleanup:
        output.mkdir(parents=True, exist_ok=False)
        cleanup.callback(output.rmdir)
        with ExitStack() as files:
            writers = {}
            for table in tables:
                path = output / f"{table}.jsonl"
                writers[table] = files.enter_context(path.open("x", encoding="utf-8"))
                cleanup.callback(path.unlink)
            for case_id in range(config.cases):
                for table, row in generate_case(config, case_id).items():
                    line = json.dumps({"case_id": case_id, **row}, allow_nan=False)
                    writers[table].write(line + "\n")

        metadata = {"schema_version": 2, "numpy_version": np.__version__, "config": asdict(config)}
        manifest_path = output / "manifest.json"
        with manifest_path.open("x", encoding="utf-8") as manifest:
            cleanup.callback(manifest_path.unlink)
            json.dump(metadata, manifest, indent=2)
            manifest.write("\n")
        cleanup.pop_all()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        config = Config(**json.loads(args.config.read_text(encoding="utf-8")))
        write_dataset(config, args.output)
    except (OSError, ValueError, TypeError) as error:
        parser.exit(2, f"Generation failed: {error}\n")
    print(f"Generated {config.cases} cases in {args.output}")


if __name__ == "__main__":
    main()
