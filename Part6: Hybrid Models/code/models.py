"""Prices and permutation-invariant features from risk-neutral basket moments."""

from copy import deepcopy
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from thesis.moment_matching.code.formulas import basket_shape, moment_matching, shifted_lognormal_price


@dataclass(frozen=True)
class Prepared:
    features: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    mm2: np.ndarray
    mm3: np.ndarray

    def anchor(self, name):
        if name == "direct":
            return np.zeros_like(self.lower)
        return getattr(self, name)


def prepare(cases):
    basket = cases.basket
    exposure = cases.spots * cases.weights / basket[:, None]
    terminal_covariance = cases.horizon[:, None, None] * cases.covariance
    variance, skew, kurtosis = basket_shape(exposure, terminal_covariance)
    sd = np.sqrt(variance)
    k = cases.strike * np.exp(-cases.rate * cases.horizon) / basket
    lower = np.maximum(1 - k, 0)
    upper = np.where(variance > 1e-12, 1, lower)
    mm2 = moment_matching(cases) / basket
    mm3 = shifted_lognormal_price(k, variance, skew, mm2)
    log_k = np.log(np.maximum(k, 1e-12))
    skew_gap = skew - (3 + variance) * sd
    kurtosis_gap = kurtosis - variance * (16 + variance * (15 + variance * (6 + variance)))
    individual_log_variance = np.einsum("ni,nii->n", exposure, terminal_covariance)
    features = np.column_stack((
        log_k, sd, log_k / np.maximum(sd, 1e-6), skew_gap, kurtosis_gap,
        (exposure**2).sum(axis=1), individual_log_variance,
    )).astype(np.float32)
    return Prepared(features, lower, upper, mm2, mm3)



def with_price_features(data, formulas):
    """Append selected analytical prices in the same units as the MLP target."""
    if not formulas:
        return data
    columns = [data.anchor(formula) for formula in formulas]
    features = np.column_stack((data.features, *columns)).astype(np.float32)
    return replace(data, features=features)


def predict(checkpoint, data):
    correction = checkpoint["network"].predict(checkpoint["scaler"].transform(data.features))
    return data.anchor(checkpoint["anchor"]) + correction * checkpoint["target_scale"] + checkpoint["target_mean"]


def fit(train, validation, train_y, validation_y, *, anchor, seed, epochs, patience):
    scaler = StandardScaler()
    x = scaler.fit_transform(train.features)
    x_val = scaler.transform(validation.features)
    target = train_y - train.anchor(anchor)
    mean = target.mean()
    scale = max(target.std(), 1e-8)
    y = ((target - mean) / scale).astype(np.float32)
    anchor_val = validation.anchor(anchor)

    model = MLPRegressor(
        hidden_layer_sizes=(64, 64, 32), activation="relu", solver="adam",
        alpha=1e-5, batch_size=256, learning_rate_init=1e-3, shuffle=False, random_state=seed,
    )
    rng = np.random.default_rng(seed)
    best_epoch, best_rmse = 0, float("inf")
    curve = []
    started = perf_counter()
    for epoch in range(1, epochs + 1):
        shuffled = rng.permutation(len(y))
        model.partial_fit(x[shuffled], y[shuffled])
        prediction = anchor_val + model.predict(x_val) * scale + mean
        prediction = np.clip(prediction, validation.lower, validation.upper)
        error = (prediction - validation_y) * 10_000
        rmse = np.sqrt(np.mean(error**2))
        curve.append({"anchor": anchor, "epoch": epoch, "validation_rmse_bps": rmse})
        if rmse < best_rmse:
            best_epoch, best_rmse = epoch, rmse
            best_network = deepcopy(model)
        if epoch == 1 or epoch % 25 == 0:
            print(f"{anchor:>6} epoch {epoch:3}: validation RMSE {rmse:6.2f} bp", flush=True)
        if epoch - best_epoch >= patience:
            break
    checkpoint = {
        "network": best_network, "scaler": scaler, "anchor": anchor,
        "target_scale": scale, "target_mean": mean,
    }
    stats = {
        "best_epoch": best_epoch, "validation_rmse_bps": best_rmse, "epochs_run": len(curve),
        "training_seconds": perf_counter() - started,
    }
    return checkpoint, curve, stats
