"""Evaluation metrics for remaining-useful-life prediction."""
from __future__ import annotations

import numpy as np


def rmse(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def nasa_score(y_true, y_pred) -> float:
    """Asymmetric scoring function from the 2008 PHM data challenge (Saxena et al.).

    d = predicted - true. Late predictions (d > 0: we say the engine has more life
    than it does) are penalised more heavily than early ones, because a late
    maintenance call is the dangerous mistake. Lower is better.
    """
    d = np.asarray(y_pred, float) - np.asarray(y_true, float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1, np.exp(d / 10.0) - 1)))
