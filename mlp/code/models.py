"""Fixed-size MLP for basket option price regression."""

from copy import deepcopy
from time import perf_counter

import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


def fit_mlp(train, validation, *, width, epochs, patience, seed):
    scaler = StandardScaler()
    train_x = scaler.fit_transform(train.model_inputs())
    validation_x = scaler.transform(validation.model_inputs())
    train_y = (train.price / train.basket).astype(np.float32)
    validation_y = validation.price / validation.basket

    model = MLPRegressor(
        hidden_layer_sizes=(width,) * 6, activation="relu", solver="adam",
        learning_rate_init=1e-3, beta_1=0.9, beta_2=0.999, batch_size=256,
        alpha=0, random_state=seed, shuffle=False,
    )
    rng = np.random.default_rng(seed)
    curve = []
    best_model, best_epoch, best_validation = None, 0, float("inf")
    start = perf_counter()
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(train_y))
        model.partial_fit(train_x[order], train_y[order])
        train_rmse = np.sqrt(np.mean((model.predict(train_x) - train_y) ** 2))
        validation_rmse = np.sqrt(np.mean((model.predict(validation_x) - validation_y) ** 2))
        curve.append({
            "epoch": epoch, "train_rmse_bps": float(10000 * train_rmse),
            "validation_rmse_bps": float(10000 * validation_rmse),
        })
        if validation_rmse < best_validation:
            best_model, best_epoch, best_validation = deepcopy(model), epoch, validation_rmse
        if epoch == 1 or epoch % 10 == 0:
            print(f"Epoch {epoch:3}: validation RMSE {10000 * validation_rmse:7.2f} bp", flush=True)
        if epoch - best_epoch >= patience:
            break
    return scaler, best_model, curve, best_epoch, perf_counter() - start
