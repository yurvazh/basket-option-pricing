"""Train and score a fixed-size basket option MLP on local synthetic splits."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from thesis.monte_carlo.code.charts import convergence, error_by_paths

from .charts import training_curve
from .data import Cases, export_training_table
from .models import fit_mlp
from thesis.moment_matching.code.formulas import moment_matching
from thesis.monte_carlo.code.numerics import PATH_COUNTS, PILOT_PATHS, REFERENCE_PATHS, mc_prefixes, reference_prices


def save_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def error_metrics(prediction, reference, basket):
    error = prediction - reference
    bps = error / basket * 10000
    total_variation = np.sum((reference / basket - np.mean(reference / basket)) ** 2)
    return {
        "mae_bps": float(np.mean(abs(bps))),
        "rmse_bps": float(np.sqrt(np.mean(bps**2))),
        "p95_abs_bps": float(np.quantile(abs(bps), 0.95)),
        "bias_bps": float(np.mean(bps)),
        "mae_price": float(np.mean(abs(error))),
        "r_squared": float(1 - np.sum((bps / 10000) ** 2) / total_variation)
        if total_variation > 0 else None,
    }


def timed_batch(predict):
    prediction = predict()  # warm-up
    times = []
    for _ in range(7):
        start = perf_counter()
        predict()
        times.append(perf_counter() - start)
    return prediction, median(times)


def run(args):
    splits = {name: Cases.load(args.data / name) for name in ("train", "validation", "test")}
    train, validation, test = (splits[name] for name in splits)
    if len({split.seed for split in splits.values()}) != 3:
        raise ValueError("Use an independent generation seed for each split.")
    if any(split.spots.shape[1] != train.spots.shape[1] for split in splits.values()):
        raise ValueError("Use the same basket size for all fixed-size MLP splits.")

    args.output.mkdir(parents=True, exist_ok=False)
    export_training_table(args.output / "ml_dataset.csv", splits)
    scaler, mlp, learning, best_epoch, training_seconds = fit_mlp(
        train, validation, width=args.width, epochs=args.epochs, patience=args.patience,
        seed=args.seed,
    )
    save_csv(args.output / "learning_curve.csv", learning)
    joblib.dump({"scaler": scaler, "mlp": mlp}, args.output / "model.joblib")

    basket = test.basket
    lower_bound = np.maximum(basket - test.strike * np.exp(-test.rate * test.horizon), 0)
    mlp_price, mlp_time = timed_batch(lambda: mlp.predict(scaler.transform(test.model_inputs())) * basket)
    mm_price, mm_time = timed_batch(lambda: moment_matching(test))

    start = perf_counter()
    reference, ref_se = reference_prices(test, seed=args.seed + 10000)
    reference_seconds = perf_counter() - start
    print(f"Computed Monte Carlo references in {reference_seconds:.2f}s", flush=True)
    mc_price, mc_se, mc_time = mc_prefixes(test, seed=args.seed + 20000)

    by_model = {
        "mlp": mlp_price, "moment_matching": mm_price, "lower_bound": lower_bound,
        **{f"mc_{n}": mc_price[:, i] for i, n in enumerate(PATH_COUNTS)},
        "mc_test_labels": test.price,
    }
    metrics = {name: error_metrics(values, reference, basket) for name, values in by_model.items()}
    for name, values in by_model.items():
        violations = (values < lower_bound - 1e-10) | (values > basket + 1e-10)
        metrics[name]["bound_violations"] = int(np.count_nonzero(violations))
    save_csv(args.output / "scores.csv", [{"method": name, **entry} for name, entry in metrics.items()])

    predictions = []
    for i, case_id in enumerate(test.ids):
        predictions.append({
            "case_id": case_id, "dimension": test.spots.shape[1], "basket_spot_t": basket[i],
            "strike": test.strike[i], "strike_over_basket": test.moneyness[i], "rate": test.rate[i],
            "h_years": test.horizon[i], "reference_price": reference[i], "reference_standard_error": ref_se[i],
            "mc_test_label_standard_error": test.standard_error[i],
            **{name: values[i] for name, values in by_model.items()},
        })
    save_csv(args.output / "test_predictions.csv", predictions)
    save_csv(args.output / "mc_convergence.csv", [
        {
            "case_id": case_id, "paths": n, "mc_price": mc_price[i, j],
            "mc_standard_error": mc_se[i, j], "reference_price": reference[i],
        }
        for i, case_id in enumerate(test.ids) for j, n in enumerate(PATH_COUNTS)
    ])

    summary = {
        "splits": {
            name: {
                "cases": len(split.ids), "seed": split.seed, "mc_paths_per_case": split.paths,
                "median_mc_standard_error_bps": float(np.median(split.standard_error / split.basket) * 10000),
                "zero_positive_payoff_cases": int((split.positive_count == 0).sum()),
            }
            for name, split in splits.items()
        },
        "reference_mc": {
            "paths": REFERENCE_PATHS, "pilot_paths": PILOT_PATHS,
            "median_standard_error_bps": float(np.median(ref_se / basket) * 10000),
            "zero_estimate_cases": int((reference == 0).sum()),
            "seconds": reference_seconds,
        },
        "mlp": {
            "hidden_layers": list(mlp.hidden_layer_sizes), "inputs": mlp.n_features_in_, "seed": args.seed,
            "best_epoch": best_epoch, "epochs_run": len(learning), "training_seconds": training_seconds,
        },
        "seconds_per_test_batch": {"mlp": mlp_time, "moment_matching": mm_time, "mc_prefixes": mc_time},
        "metrics": metrics,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")

    convergence(args.output, test, mc_price, mc_se, reference)
    error_by_paths(args.output, metrics, test.paths)
    training_curve(args.output, learning, best_epoch)
    print(f"Benchmark complete. Scores in {args.output / 'scores.csv'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--width", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=18)
    parser.add_argument("--seed", type=int, default=3137)
    args = parser.parse_args()
    if min(args.width, args.epochs, args.patience) < 1:
        parser.error("width, epochs and patience must be positive")
    with threadpool_limits(limits=1):
        run(args)


if __name__ == "__main__":
    main()
