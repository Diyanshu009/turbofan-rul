"""Sensitivity of the gradient-boosting result to two preprocessing choices.

    python -m rul.ablation --data data/CMAPSSData --subset FD001

The main result fixes the RUL cap at 125 and the window at 30 cycles, both
chosen from the literature before any test score was seen. This script varies
one at a time and reports cross-validation and test RMSE for each setting.

It is a sensitivity check, not a tuning step: the reported model does not
change based on these numbers, because choosing a setting by its test score
would leak the test set into model selection.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load_subset
from .experiment import cross_validate, prepare
from .features import last_cycle_rows
from .metrics import nasa_score, rmse
from .models import build_models, clip_predictions

CAPS = [100, 115, 125, 135, 150]
WINDOWS = [10, 20, 30, 40, 50]


def evaluate(train, test, test_rul, cap, window, seed, folds):
    tr, te, cols, _ = prepare(train, test, cap, window)
    te_last = last_cycle_rows(te)
    y = test_rul.loc[te_last["unit"]].to_numpy()
    factory = lambda: build_models(seed)["gradient_boosting"]
    cv_mean, cv_std = cross_validate(factory, train, cap, window, folds, seed)
    m = factory()
    m.fit(tr[cols], tr["rul"])
    p = clip_predictions(m.predict(te_last[cols]), cap)
    return {
        "rul_cap": cap, "window": window,
        "cv_rmse_mean": round(cv_mean, 2), "cv_rmse_std": round(cv_std, 2),
        "test_rmse": round(rmse(y, p), 2),
        "test_rmse_capped_truth": round(rmse(np.minimum(y, cap), p), 2),
        "test_nasa_score": round(nasa_score(y, p), 1),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--subset", default="FD001")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    train, test, test_rul = load_subset(a.data, a.subset)
    rows = []
    for cap in CAPS:
        rows.append({"varied": "rul_cap", **evaluate(train, test, test_rul, cap, 30, a.seed, a.folds)})
        print(rows[-1], flush=True)
    for w in WINDOWS:
        if w == 30:
            continue  # already measured above with cap 125
        rows.append({"varied": "window", **evaluate(train, test, test_rul, 125, w, a.seed, a.folds)})
        print(rows[-1], flush=True)

    out = Path(a.out) / a.subset
    out.mkdir(parents=True, exist_ok=True)
    (out / "ablation.json").write_text(json.dumps(rows, indent=2))
    pd.DataFrame(rows).to_markdown(out / "ablation.md", index=False)


if __name__ == "__main__":
    main()
