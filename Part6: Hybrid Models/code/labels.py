"""Save independent Monte Carlo plug-in reference labels for one split."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from thesis.mlp.code.data import Cases
from thesis.monte_carlo.code.numerics import PILOT_PATHS, REFERENCE_METHOD, reference_prices


def feature_digest(directory):
    with (directory / "features.jsonl").open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def load_reference(path, data_dir, expected_ids):
    with np.load(path, allow_pickle=False) as payload:
        if "method" not in payload or payload["method"].item() != REFERENCE_METHOD:
            raise ValueError(f"Reference {path} needs to be regenerated with the current Monte Carlo method.")
        if payload["feature_digest"].item() != feature_digest(data_dir):
            raise ValueError(f"Reference {path} was calculated from a different features file.")
        if not np.array_equal(payload["case_ids"], expected_ids):
            raise ValueError(f"Reference {path} has different case identifiers.")
        return payload["price"], payload["standard_error"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--paths", required=True, type=int)
    parser.add_argument("--pilot-paths", type=int, default=PILOT_PATHS)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Reference output already exists. Choose a new path.")
    with threadpool_limits(limits=1):
        cases = Cases.load(args.data)
        price, se = reference_prices(cases, seed=args.seed, paths=args.paths, pilot_paths=args.pilot_paths)
    with args.output.open("xb") as file:
        np.savez_compressed(
            file, case_ids=cases.ids, feature_digest=feature_digest(args.data),
            price=price, standard_error=se, method=REFERENCE_METHOD,
            seed=args.seed, paths=args.paths, pilot_paths=args.pilot_paths,
        )
    median_se = np.median(se / cases.basket) * 10_000
    print(f"{args.output.name}: {len(cases.ids)} references, median SE {median_se:.2f} bp.", flush=True)


if __name__ == "__main__":
    main()
