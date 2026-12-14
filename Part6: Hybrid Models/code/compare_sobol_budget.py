"""Compare the MM3 residual model with two budgets for training prices."""

import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from thesis.mlp.code.run import error_metrics, save_csv

from .models import fit, predict, prepare
from .run import load_split


SEEDS = (6194, 14417, 8423)


def load_training_labels(data, path, power, repeats):
    with np.load(path, allow_pickle=False) as metadata:
        if (int(metadata["power"]), int(metadata["repeats"])) != (power, repeats):
            raise ValueError(f"{path} has the wrong budget. Expected {repeats} × {2**power}.")
    return load_split(data, path)


def reference_noise(split, budget, standard_error, basket):
    se_bps = 10_000 * standard_error / basket
    return {
        "split": split,
        "budget": budget,
        "median_se_bps": float(np.median(se_bps)),
        "rms_se_bps": float(np.sqrt(np.mean(se_bps**2))),
    }


def compare(args):
    train, old_price, old_se = load_training_labels(args.train, args.references / "train.npz", 11, 4)
    _, new_price, new_se = load_training_labels(args.train, args.new_train, 13, 8)
    validation, val_price, _ = load_split(args.validation, args.references / "validation.npz")
    test, test_price, test_se = load_split(args.test, args.references / "test.npz")
    _, test_repeat, _ = load_split(args.test, args.references / "test_repeat.npz")
    if len({train.seed, validation.seed, test.seed}) != 3:
        raise ValueError("Train, validation and test must have distinct generation seeds.")

    train_inputs, val_inputs, test_inputs = map(prepare, (train, validation, test))
    train_basket, test_basket = train.basket, test.basket
    val_y = val_price / validation.basket

    rows = []
    args.output.mkdir(parents=True, exist_ok=False)
    for seed in SEEDS:
        row = {"seed": seed}
        for budget, target in (("old", old_price), ("new", new_price)):
            checkpoint, _, _ = fit(
                train_inputs, val_inputs, target / train_basket, val_y,
                anchor="mm3", seed=seed, epochs=180, patience=22,
            )
            normalized_price = np.clip(predict(checkpoint, test_inputs), test_inputs.lower, test_inputs.upper)
            prediction = normalized_price * test_basket
            row[f"rmse_{budget}_bps"] = error_metrics(prediction, test_price, test_basket)["rmse_bps"]
            row[f"rmse_repeat_{budget}_bps"] = error_metrics(prediction, test_repeat, test_basket)["rmse_bps"]
        rows.append(row)

    median = {key: float(np.median([row[key] for row in rows])) for key in rows[0] if key != "seed"}
    rows.append({"seed": "median", **median})
    for row in rows:
        row["rmse_improvement_pct"] = 100 * (1 - row["rmse_new_bps"] / row["rmse_old_bps"])

    save_csv(args.output / "sobol_train_budget.csv", rows)
    save_csv(args.output / "sobol_train_budget_noise.csv", [
        reference_noise("train", "4x2048", old_se, train_basket),
        reference_noise("train", "8x8192", new_se, train_basket),
        reference_noise("test", "8x8192", test_se, test_basket),
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "validation", "test", "references", "new-train", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    with threadpool_limits(limits=1):
        compare(parser.parse_args())


if __name__ == "__main__":
    main()
