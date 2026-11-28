"""Model zoo. Every model exposes fit(X, y) / predict(X) (scikit-learn API)."""
from __future__ import annotations

import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def build_models(seed: int = 0) -> dict:
    return {
        # Predicts the training mean: the bar every real model must beat.
        "mean_baseline": DummyRegressor(strategy="mean"),
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "random_forest": RandomForestRegressor(
            n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=seed
        ),
        "gradient_boosting": HistGradientBoostingRegressor(
            max_iter=500, learning_rate=0.05, max_leaf_nodes=31,
            l2_regularization=1.0, random_state=seed,
        ),
        "mlp": make_pipeline(
            StandardScaler(),
            MLPRegressor(hidden_layer_sizes=(128, 64), alpha=1e-3, early_stopping=True,
                         max_iter=300, random_state=seed),
        ),
    }


def clip_predictions(pred, cap: int) -> np.ndarray:
    return np.clip(pred, 0, cap)
