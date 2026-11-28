"""Loading and preparing the NASA C-MAPSS turbofan degradation dataset.

Each raw file is whitespace-separated with 26 columns:
unit id, cycle, 3 operational settings, 21 sensor readings.
Train files run every engine to failure. Test files stop early; RUL_FD00X.txt
gives the true remaining cycles at the last test row for each engine.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SETTINGS = [f"setting_{i}" for i in range(1, 4)]
SENSORS = [f"s_{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle", *SETTINGS, *SENSORS]

# Common practice in the C-MAPSS literature: true RUL early in an engine's life
# is not learnable (the engine looks healthy), so the target is capped.
DEFAULT_RUL_CAP = 125


def read_raw(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None)
    df = df.iloc[:, : len(COLUMNS)]  # some copies have trailing empty columns
    df.columns = COLUMNS
    return df


def load_subset(data_dir: str | Path, subset: str = "FD001"):
    """Return (train, test, test_rul) for one C-MAPSS subset."""
    data_dir = Path(data_dir)
    train = read_raw(data_dir / f"train_{subset}.txt")
    test = read_raw(data_dir / f"test_{subset}.txt")
    rul = pd.read_csv(data_dir / f"RUL_{subset}.txt", sep=r"\s+", header=None).iloc[:, 0]
    rul.index = np.arange(1, len(rul) + 1)  # engine ids are 1-based
    return train, test, rul


def add_train_rul(train: pd.DataFrame, cap: int | None = DEFAULT_RUL_CAP) -> pd.DataFrame:
    """Label each training row with remaining cycles until that engine fails."""
    out = train.copy()
    last = out.groupby("unit")["cycle"].transform("max")
    out["rul"] = last - out["cycle"]
    if cap is not None:
        out["rul"] = out["rul"].clip(upper=cap)
    return out


def informative_sensors(train: pd.DataFrame, tol: float = 1e-6) -> list[str]:
    """Sensors that actually vary. In FD001, about 7 of the 21 are constant."""
    return [c for c in SENSORS if train[c].std() > tol]


def operating_condition(df: pd.DataFrame, decimals: int = 0) -> pd.Series:
    """Label each row's flight regime.

    FD002/FD004 mix six operating conditions. Rounding the settings separates them
    cleanly; FD001/FD003 collapse to a single condition.
    """
    keys = df[SETTINGS].round(decimals).astype(str).agg("|".join, axis=1)
    return keys.astype("category").cat.codes


class ConditionScaler:
    """Z-score sensors separately within each operating condition.

    Fit on train only, apply to test, so no test statistics leak into training.
    """

    def __init__(self, sensors: list[str]):
        self.sensors = sensors
        self.stats: dict[str, tuple[pd.Series, pd.Series]] = {}

    @staticmethod
    def _keys(df):
        return df[SETTINGS].round(0).astype(str).agg("|".join, axis=1)

    def fit(self, df: pd.DataFrame) -> "ConditionScaler":
        keys = self._keys(df)
        for k, g in df.groupby(keys):
            sd = g[self.sensors].std().replace(0, 1.0).fillna(1.0)
            self.stats[k] = (g[self.sensors].mean(), sd)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        # Real C-MAPSS files store some sensors as integers; scaled values are floats.
        out[self.sensors] = out[self.sensors].astype(float)
        keys = self._keys(df)
        for k, idx in out.groupby(keys).groups.items():
            if k not in self.stats:
                raise KeyError(f"operating condition {k} not seen in training data")
            mean, sd = self.stats[k]
            out.loc[idx, self.sensors] = (out.loc[idx, self.sensors] - mean) / sd
        return out
