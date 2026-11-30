"""Run the full benchmark on one C-MAPSS subset.

    python -m rul.experiment --data data/CMAPSSData --subset FD001

Writes results/<subset>/metrics.json, a results table, and plots.
Model selection uses grouped cross-validation over *engines* (never rows), so
cycles from one engine never appear in both train and validation folds.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from .data import ConditionScaler, add_train_rul, informative_sensors, load_subset, DEFAULT_RUL_CAP
from .features import feature_columns, last_cycle_rows, window_features
from .metrics import nasa_score, rmse
from .models import build_models, clip_predictions


def prepare(train, test, cap, window):
    sensors = informative_sensors(train)
    scaler = ConditionScaler(sensors).fit(train)
    tr = window_features(add_train_rul(scaler.transform(train), cap), sensors, window)
    te = window_features(scaler.transform(test), sensors, window)
    return tr, te, feature_columns(sensors), sensors


def cross_validate(model_factory, train, cap, window, folds=5, seed=0):
    """Grouped CV on the raw training frame.

    Sensor selection, the per-condition scaler and the features are rebuilt inside every fold from
    the fitting engines only, so no statistic of a validation engine reaches its own model.
    """
    gkf = GroupKFold(n_splits=folds)
    rng = np.random.default_rng(seed)
    scores = []
    for fit_idx, val_idx in gkf.split(train, groups=train["unit"]):
        fit_df, val_df = train.iloc[fit_idx], train.iloc[val_idx]
        fit_tr, val_tr, cols, _ = prepare(fit_df, val_df, cap, window)
        val_tr = add_train_rul(val_tr, cap)  # validation engines ran to failure, so their RUL is known
        m = model_factory()
        m.fit(fit_tr[cols], fit_tr["rul"])
        # Score like the official test set: each validation engine is cut off at one random cycle
        # and predicted once, there. Scoring every row instead would weight long-lived engines more
        # and include many easy, capped early-life rows, making CV look better than the test.
        cut = val_tr.groupby("unit", group_keys=False).apply(lambda g: g.iloc[[rng.integers(len(g))]])
        p = clip_predictions(m.predict(cut[cols]), cap)
        scores.append(rmse(cut["rul"], p))
    return float(np.mean(scores)), float(np.std(scores))


def run(data_dir, subset="FD001", cap=DEFAULT_RUL_CAP, window=30, seed=0, out_dir="results", folds=5):
    train, test, test_rul = load_subset(data_dir, subset)
    tr, te, cols, sensors = prepare(train, test, cap, window)
    te_last = last_cycle_rows(te)
    y_test = test_rul.loc[te_last["unit"]].to_numpy()

    results, preds = [], {}
    for name in build_models(seed):
        factory = lambda n=name: build_models(seed)[n]
        cv_mean, cv_std = cross_validate(factory, train, cap, window, folds, seed)
        t0 = time.perf_counter()
        model = factory()
        model.fit(tr[cols], tr["rul"])
        train_s = time.perf_counter() - t0
        p = clip_predictions(model.predict(te_last[cols]), cap)
        preds[name] = p
        results.append({
            "model": name,
            "cv_rmse_mean": round(cv_mean, 2),
            "cv_rmse_std": round(cv_std, 2),
            "test_rmse": round(rmse(y_test, p), 2),
            "test_nasa_score": round(nasa_score(y_test, p), 1),
            # Many papers also cap the *test* truth at the same value; reported for comparability only.
            "test_rmse_capped_truth": round(rmse(np.minimum(y_test, cap), p), 2),
            "train_seconds": round(train_s, 2),
        })
        print(f"{name:18s} cv={cv_mean:6.2f}±{cv_std:4.2f}  test_rmse={results[-1]['test_rmse']:6.2f}  "
              f"score={results[-1]['test_nasa_score']:9.1f}")

    out = Path(out_dir) / subset
    out.mkdir(parents=True, exist_ok=True)
    meta = {"subset": subset, "rul_cap": cap, "window": window, "seed": seed,
            "n_train_engines": int(train["unit"].nunique()), "n_test_engines": int(len(y_test)),
            "sensors_used": sensors, "results": results}
    (out / "metrics.json").write_text(json.dumps(meta, indent=2))
    pd.DataFrame(results).to_markdown(out / "results.md", index=False)
    _plot(out, y_test, preds, results)
    return meta


def _plot(out, y_test, preds, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    best = min(results, key=lambda r: r["test_rmse"])["model"]
    order = np.argsort(y_test)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(y_test[order], label="true RUL", color="#222", lw=2)
    ax.plot(preds[best][order], label=f"{best} prediction", color="#1f6feb", lw=1.4, alpha=.85)
    ax.set_xlabel("test engines (sorted by true RUL)"); ax.set_ylabel("remaining cycles")
    ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(out / "predictions.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.5))
    names = [r["model"] for r in results]; vals = [r["test_rmse"] for r in results]
    ax.barh(names, vals, color=["#8b949e" if n == "mean_baseline" else "#1f6feb" for n in names])
    for i, v in enumerate(vals):
        ax.text(v + 0.3, i, f"{v:.1f}", va="center", fontsize=9)
    ax.set_xlabel("test RMSE (cycles, lower is better)"); ax.invert_yaxis()
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(out / "rmse_by_model.png", dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder with train_/test_/RUL_FD00X.txt")
    ap.add_argument("--subset", default="FD001", choices=["FD001", "FD002", "FD003", "FD004"])
    ap.add_argument("--cap", type=int, default=DEFAULT_RUL_CAP)
    ap.add_argument("--window", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    run(a.data, a.subset, a.cap, a.window, a.seed, a.out, a.folds)


if __name__ == "__main__":
    main()
