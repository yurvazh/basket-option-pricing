"""Compare direct and residual MLPs against moment matching on a fresh test split."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from thesis.mlp.code.data import Cases
from thesis.mlp.code.run import error_metrics, save_csv

from .labels import load_reference
from .models import fit, predict, prepare, with_price_features

MODELS = {
    "direct_mlp": ("direct", ()),
    "mm2_plus_mlp": ("mm2", ()),
    "mm3_plus_mlp": ("mm3", ()),
}
PRICE_FEATURE_MODELS = {
    "direct_mlp_mm2": ("direct", ("mm2",)),
    "direct_mlp_mm3": ("direct", ("mm3",)),
    "direct_mlp_mm2_mm3": ("direct", ("mm2", "mm3")),
}


def paired_mae_gain(reference, baseline, model, basket, resamples):
    improvement = 10_000 * (abs(baseline - reference) - abs(model - reference)) / basket
    quantiles = np.quantile(improvement[resamples].mean(axis=1), [0.025, 0.975])
    return {
        "mae_gain_bps": float(improvement.mean()),
        "mae_gain_ci95_low": float(quantiles[0]),
        "mae_gain_ci95_high": float(quantiles[1]),
    }


def load_split(path, reference):
    cases = Cases.load(path)
    prices, se = load_reference(reference, path, cases.ids)
    return cases, prices, se


def evaluate(args):
    args.output.mkdir(parents=True, exist_ok=False)
    train, train_price, train_se = load_split(args.train, args.references / "train.npz")
    validation, val_price, val_se = load_split(args.validation, args.references / "validation.npz")
    test, reference, reference_se = load_split(args.test, args.references / "test.npz")
    if len({train.seed, validation.seed, test.seed}) != 3:
        raise ValueError("Train, validation and test must have distinct generation seeds.")
    train_inputs, val_inputs = prepare(train), prepare(validation)
    train_y, val_y = train_price / train.basket, val_price / validation.basket

    models = {**MODELS, **PRICE_FEATURE_MODELS} if args.price_features else MODELS
    checkpoints, curves, training_stats = {}, [], {}
    for method, (anchor, formulas) in models.items():
        fit_inputs = with_price_features(train_inputs, formulas)
        validation_inputs = with_price_features(val_inputs, formulas)
        print(f"Fitting {method} ({fit_inputs.features.shape[1]} features)", flush=True)
        checkpoint, curve, stats = fit(
            fit_inputs, validation_inputs, train_y, val_y, anchor=anchor,
            seed=args.seed, epochs=args.epochs, patience=args.patience,
        )
        checkpoint["price_features"] = formulas
        checkpoints[method] = checkpoint
        curves.extend({"method": method, **row} for row in curve)
        training_stats[method] = stats
    joblib.dump(checkpoints, args.output / "models.joblib")
    save_csv(args.output / "validation_curve.csv", curves)

    test_inputs = prepare(test)
    basket = test.basket
    predictions = {
        "moment_matching_2": test_inputs.mm2 * basket,
        "moment_matching_3": test_inputs.mm3 * basket,
    }
    violations, raw_metrics = {}, {}
    for method, checkpoint in checkpoints.items():
        raw = predict(checkpoint, with_price_features(test_inputs, checkpoint["price_features"]))
        violations[method] = int(np.count_nonzero(
            (raw < test_inputs.lower - 1e-10) | (raw > test_inputs.upper + 1e-10)
        ))
        raw_metrics[method] = error_metrics(raw * basket, reference, basket)
        predictions[method] = np.clip(raw, test_inputs.lower, test_inputs.upper) * basket
    if args.original_model:
        model = joblib.load(args.original_model)
        predictions["original_mlp"] = model["mlp"].predict(
            model["scaler"].transform(test.model_inputs())
        ) * basket

    metrics = {name: error_metrics(price, reference, basket) for name, price in predictions.items()}
    save_csv(args.output / "scores.csv", [{"method": name, **score} for name, score in metrics.items()])
    save_csv(args.output / "test_predictions.csv", [
        {
            "case_id": case_id, "basket_spot_t": basket[i],
            "strike_over_basket": test.moneyness[i], "reference_price": reference[i],
            "reference_se": reference_se[i],
            **{method: prices[i] for method, prices in predictions.items()},
        }
        for i, case_id in enumerate(test.ids)
    ])
    rng = np.random.default_rng(71964)
    resamples = rng.integers(len(basket), size=(2000, len(basket)))
    gains = [
        {
            "model": model, "baseline": baseline,
            **paired_mae_gain(reference, predictions[baseline], predictions[model], basket, resamples),
        }
        for model in checkpoints
        for baseline in ("moment_matching_2", "moment_matching_3", "direct_mlp") if baseline != model
    ]
    save_csv(args.output / "paired_mae_gains.csv", gains)
    summary = {
        "model_seed": args.seed,
        "split_sizes": {"train": len(train.ids), "validation": len(validation.ids), "test": len(test.ids)},
        "generation_seeds": {"train": train.seed, "validation": validation.seed, "test": test.seed},
        "median_reference_se_bps": {
            "train": float(np.median(train_se / train.basket) * 10_000),
            "validation": float(np.median(val_se / validation.basket) * 10_000),
            "test": float(np.median(reference_se / basket) * 10_000),
        },
        "training": training_stats, "raw_bound_violations": violations,
        "raw_mlp_metrics": raw_metrics, "metrics": metrics,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    for name, score in metrics.items():
        print(f"{name:20} MAE {score['mae_bps']:6.2f} bp  RMSE {score['rmse_bps']:6.2f} bp", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "validation", "test", "references", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--original-model", type=Path)
    parser.add_argument("--price-features", action="store_true", help="Also fit direct MLPs with MM2 and/or MM3 as inputs.")
    parser.add_argument("--seed", type=int, default=6194)
    parser.add_argument("--epochs", type=int, default=180)
    parser.add_argument("--patience", type=int, default=22)
    args = parser.parse_args()
    if min(args.epochs, args.patience) < 1 or args.seed < 0:
        parser.error("epochs and patience must be positive, seed must be nonnegative.")
    with threadpool_limits(limits=1):
        evaluate(args)


if __name__ == "__main__":
    main()
