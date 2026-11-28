"""Turn per-cycle sensor readings into model features.

Single-cycle readings are noisy. Each row gets summaries of its trailing window
(mean, std, slope) per sensor, computed only from the past, so a model never
sees future cycles of the same engine.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _rolling_sum(g, s: pd.Series, window: int) -> pd.Series:
    return s.groupby(g, sort=False).rolling(window, min_periods=1).sum().reset_index(level=0, drop=True)


def window_features(df: pd.DataFrame, sensors: list[str], window: int = 30) -> pd.DataFrame:
    """Add rolling mean/std/slope columns per sensor, computed within each unit.

    The slope is the least-squares trend over the trailing window, computed in
    closed form from rolling sums (n*Sxy - Sx*Sy) / (n*Sxx - Sx^2) instead of
    fitting a line per row (measured 2.9 s -> 0.22 s on ~23k rows).
    """
    parts = [df]
    unit = df["unit"]
    g = df.groupby("unit", sort=False)
    x = g.cumcount().astype(float)  # position within each engine
    n = _rolling_sum(unit, pd.Series(1.0, index=df.index), window)
    sx = _rolling_sum(unit, x, window)
    sxx = _rolling_sum(unit, x * x, window)
    denom = (n * sxx - sx * sx).replace(0, np.nan)
    for s in sensors:
        roll = g[s].rolling(window, min_periods=1)
        y = df[s].astype(float)
        sy = _rolling_sum(unit, y, window)
        sxy = _rolling_sum(unit, x * y, window)
        feats = pd.DataFrame(
            {
                f"{s}_mean": roll.mean().reset_index(level=0, drop=True),
                f"{s}_std": roll.std().reset_index(level=0, drop=True).fillna(0.0),
                f"{s}_slope": ((n * sxy - sx * sy) / denom).fillna(0.0),
            }
        )
        parts.append(feats.loc[df.index])
    out = pd.concat(parts, axis=1)
    out["cycle_norm"] = out["cycle"] / 400.0  # longest engines run ~360 cycles
    return out


def feature_columns(sensors: list[str]) -> list[str]:
    cols = []
    for s in sensors:
        cols += [s, f"{s}_mean", f"{s}_std", f"{s}_slope"]
    return cols + ["cycle_norm"]


def last_cycle_rows(df: pd.DataFrame) -> pd.DataFrame:
    """The final observed row of each test engine: the one RUL_FD00X.txt scores."""
    return df.loc[df.groupby("unit")["cycle"].idxmax()].sort_values("unit")
