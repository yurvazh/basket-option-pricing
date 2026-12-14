"""Load the contract and its plug-in MC label, joined by case_id."""

import csv
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Cases:
    ids: np.ndarray
    spots: np.ndarray
    weights: np.ndarray
    covariance: np.ndarray
    strike: np.ndarray
    rate: np.ndarray
    horizon: np.ndarray
    price: np.ndarray
    standard_error: np.ndarray
    positive_count: np.ndarray
    seed: int
    paths: int

    @classmethod
    def load(cls, directory: Path):
        manifest = json.loads((directory / "manifest.json").read_text())
        cfg = manifest["config"]
        if len(cfg["dimensions"]) != 1:
            raise ValueError("The fixed-size MLP needs a single basket size per split.")

        def read_rows(table):
            with (directory / f"{table}.jsonl").open() as source:
                rows = [json.loads(line) for line in source]
            if len(rows) != cfg["cases"]:
                raise ValueError(f"{directory}/{table}: row count disagrees with manifest.")
            return rows

        features = read_rows("features")
        labels = read_rows("labels")
        ids = [row["case_id"] for row in features]
        if ids != [row["case_id"] for row in labels] or len(set(ids)) != len(ids):
            raise ValueError(f"{directory}: features and labels must align by unique case_id.")

        columns = [np.asarray([row[key] for row in features]) for key in (
            "spot_t", "weights", "annual_covariance", "strike", "rate", "h_years",
        )]
        targets = [np.asarray([row[key] for row in labels]) for key in (
            "price", "mc_standard_error", "positive_payoff_count",
        )]
        return cls(np.asarray(ids), *columns, *targets, seed=cfg["seed"], paths=cfg["mc_paths"])

    @property
    def basket(self):
        return np.sum(self.spots * self.weights, axis=1)

    @property
    def moneyness(self):
        return self.strike / self.basket

    def model_inputs(self):
        """Only observable contract inputs and covariance estimated before expiry."""
        basket = self.basket
        vol = np.sqrt(np.diagonal(self.covariance, axis1=1, axis2=2))
        i, j = np.triu_indices(self.spots.shape[1], k=1)
        scale = vol[:, i] * vol[:, j]
        correlation = np.divide(
            self.covariance[:, i, j], scale, out=np.zeros_like(scale), where=scale > 0,
        )
        return np.column_stack((
            self.spots / basket[:, None], self.weights, vol, correlation,
            self.strike / basket, self.rate, self.horizon,
        )).astype(np.float32)

    def feature_names(self):
        d = self.spots.shape[1]
        return [
            *[f"spot_{i}_over_basket" for i in range(1, d + 1)],
            *[f"weight_{i}" for i in range(1, d + 1)],
            *[f"annual_vol_{i}" for i in range(1, d + 1)],
            *[f"corr_{i}_{j}" for i in range(1, d + 1) for j in range(i + 1, d + 1)],
            "strike_over_basket", "rate", "h_years",
        ]

    def pricing_inputs(self, index):
        return (
            self.spots[index], self.weights[index], self.strike[index],
            self.rate[index], self.horizon[index], self.covariance[index],
        )


def export_training_table(path, splits):
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        feature_names = splits["train"].feature_names()
        writer.writerow([
            "split", "case_id", "basket_spot_t", *feature_names,
            "target_mc_price_over_basket", "mc_se_over_basket", "positive_payoff_count",
        ])
        for name, cases in splits.items():
            for case_id, basket, row, price, se, count in zip(
                cases.ids, cases.basket, cases.model_inputs(), cases.price,
                cases.standard_error, cases.positive_count, strict=True,
            ):
                writer.writerow([name, case_id, basket, *row, price / basket, se / basket, count])
