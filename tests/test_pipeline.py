import json

import numpy as np
import pandas as pd
import pytest

from rul.data import COLUMNS, ConditionScaler, add_train_rul, informative_sensors, load_subset
from rul.experiment import run
from rul.features import last_cycle_rows, window_features
from rul.metrics import nasa_score, rmse
from rul.synthetic import write_fake_subset


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    return write_fake_subset(tmp_path_factory.mktemp("cmapss"), n_train=30, n_test=12)


def test_load_shapes(data_dir):
    train, test, rul = load_subset(data_dir)
    assert list(train.columns) == COLUMNS
    assert rul.index.min() == 1 and len(rul) == test["unit"].nunique()


def test_rul_labels_count_down_to_zero_and_are_capped(data_dir):
    train, _, _ = load_subset(data_dir)
    lab = add_train_rul(train, cap=125)
    for _, g in lab.groupby("unit"):
        assert g["rul"].iloc[-1] == 0
        assert g["rul"].max() <= 125
        assert (np.diff(g["rul"].to_numpy()) <= 0).all()


def test_constant_sensors_are_dropped(data_dir):
    train, _, _ = load_subset(data_dir)
    used = informative_sensors(train)
    assert "s_1" not in used and len(used) == 14


def test_scaler_fits_on_train_only(data_dir):
    train, test, _ = load_subset(data_dir)
    sensors = informative_sensors(train)
    sc = ConditionScaler(sensors).fit(train)
    t = sc.transform(train)
    assert np.allclose(t[sensors].mean(), 0, atol=1e-6)
    # test is transformed with train stats, so its mean need not be 0
    sc.transform(test)


def test_window_features_never_look_ahead(data_dir):
    train, _, _ = load_subset(data_dir)
    sensors = informative_sensors(train)
    full = window_features(train, sensors, window=10)
    one = train[train["unit"] == 1]
    cut = one.iloc[:50]
    partial = window_features(cut, sensors, window=10)
    cols = [f"{sensors[0]}_mean", f"{sensors[0]}_slope"]
    assert np.allclose(full.loc[cut.index, cols], partial[cols])


def test_last_cycle_rows_one_per_engine(data_dir):
    _, test, _ = load_subset(data_dir)
    last = last_cycle_rows(test)
    assert len(last) == test["unit"].nunique()
    assert (last.set_index("unit")["cycle"] == test.groupby("unit")["cycle"].max()).all()


def test_metrics():
    assert rmse([10, 20], [10, 20]) == 0
    assert rmse([0, 0], [3, 4]) == pytest.approx(np.sqrt(12.5))
    # late (over-estimate) is penalised more than early by the same amount
    assert nasa_score([50], [60]) > nasa_score([50], [40]) > 0


def test_end_to_end_beats_mean_baseline(data_dir, tmp_path):
    meta = run(data_dir, out_dir=tmp_path, folds=3)
    res = {r["model"]: r for r in meta["results"]}
    assert res["gradient_boosting"]["test_rmse"] < res["mean_baseline"]["test_rmse"]
    saved = json.loads((tmp_path / "FD001" / "metrics.json").read_text())
    assert saved["n_test_engines"] == 12
    assert (tmp_path / "FD001" / "rmse_by_model.png").exists()


def test_fast_slope_matches_polyfit(data_dir):
    train, _, _ = load_subset(data_dir)
    s = informative_sensors(train)[0]
    one = train[train["unit"] == 2].reset_index(drop=True)
    feats = window_features(one, [s], window=15)
    for row in (0, 5, 14, 40, len(one) - 1):
        lo = max(0, row - 14)
        y = one[s].iloc[lo:row + 1].to_numpy()
        expected = 0.0 if len(y) < 2 else np.polyfit(np.arange(len(y)), y, 1)[0]
        assert feats[f"{s}_slope"].iloc[row] == pytest.approx(expected, abs=1e-6)


def test_scaler_handles_integer_sensor_columns(data_dir):
    # The real C-MAPSS files store some sensors as integers (found on the first real FD001 run).
    train, _, _ = load_subset(data_dir)
    sensors = informative_sensors(train)
    train = train.copy()
    train[sensors[0]] = (train[sensors[0]] * 10).round().astype("int64")
    t = ConditionScaler(sensors).fit(train).transform(train)
    assert t[sensors[0]].dtype == float and abs(t[sensors[0]].mean()) < 1e-6


def test_cv_fits_scaler_without_validation_engines(data_dir, monkeypatch):
    """Every scaler fitted during CV sees only that fold's fitting engines."""
    from sklearn.dummy import DummyRegressor
    from sklearn.model_selection import GroupKFold

    from rul import experiment
    from rul.data import ConditionScaler, load_subset

    train, _, _ = load_subset(data_dir, "FD001")
    seen = []
    real_fit = ConditionScaler.fit

    def spy(self, df):
        seen.append(set(df["unit"]))
        return real_fit(self, df)

    monkeypatch.setattr(ConditionScaler, "fit", spy)
    experiment.cross_validate(lambda: DummyRegressor(), train, cap=125, window=30, folds=3, seed=0)
    folds = list(GroupKFold(n_splits=3).split(train, groups=train["unit"]))
    assert len(seen) == len(folds)
    for units, (_, val_idx) in zip(seen, folds):
        assert units.isdisjoint(set(train.iloc[val_idx]["unit"]))
